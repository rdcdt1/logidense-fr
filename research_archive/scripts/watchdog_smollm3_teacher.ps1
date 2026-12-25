# Watchdog for the SmolLM3 teacher-adapter eval (base already evaluated).
# Two stages: teacher Big-5 + teacher disjunctive, vLLM FP8, --resume.
Add-Type -Namespace Native -Name Kernel32 -MemberDefinition @'
[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint esFlags);
'@
$root = "C:\Users\Iphone\logidense-fr"
$log = Join-Path $root "results\smollm3_teacher_watchdog.log"
$r = "/mnt/c/Users/Iphone/logidense-fr/results"
$a = "/mnt/c/Users/Iphone/logidense-fr/adapters/smollm3_teacher"
$py = "~/vllm-venv/bin/python"
$e = "/mnt/c/Users/Iphone/logidense-fr/smollm3_vllm_eval.py"
$env = "export PATH=/usr/local/cuda-13.1/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin CUDA_HOME=/usr/local/cuda-13.1 && "
$big = "--categories bbh,mmlu_pro,math_bench,code_creation,arc --limit 50 --modes cot --seed 999 --difficulty hard --max-new-tokens 16384"
$disj = "--categories disjunctive --modes symbolic --limit 50 --seed 999 --max-new-tokens 8192"
$chain = $env + "$py -u $e $big --adapter $a --resume --out $r/smollm3_teacher_big.jsonl && " +
         "$py -u $e $disj --adapter $a --resume --out $r/smollm3_teacher_disj.jsonl"
$checkPy = Join-Path $root "check_smollm3_teacher_done.py"
while ($true) {
  [Native.Kernel32]::SetThreadExecutionState([uint32]0x80000001L) | Out-Null
  $status = python $checkPy
  if ($status -eq "OK") {
    Add-Content $log "$(Get-Date -Format s) ALL COMPLETE"
    break
  }
  Add-Content $log "$(Get-Date -Format s) launching chain (status=$status)"
  wsl -d Debian -- bash -lc $chain
  Add-Content $log "$(Get-Date -Format s) chain exited code=$LASTEXITCODE"
  Start-Sleep -Seconds 30
}