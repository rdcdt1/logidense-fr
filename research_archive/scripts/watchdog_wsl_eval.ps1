# Watchdog for the WSL Qwen3.5 eval chain. The WSL VM can stop silently
# (2026-11-17: eval died at 36/250, VM uptime reset, no host reboot/sleep).
# Restarts the 4-stage chain with --resume until all result files complete;
# completed records are never recomputed. Also holds Windows sleep off.
Add-Type -Namespace Native -Name Kernel32 -MemberDefinition @'
[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint esFlags);
'@
$root = "C:\Users\Iphone\logidense-fr"
$log = Join-Path $root "results\wsl_eval_watchdog.log"
$m = "/home/rdcdt/models/Qwen3.5-4B"
$e = "/mnt/c/Users/Iphone/logidense-fr/run_eval_wsl.py"
$r = "/mnt/c/Users/Iphone/logidense-fr/results"
$a = "/mnt/c/Users/Iphone/logidense-fr/adapters/qwen35_coding_ood"
$py = "~/ldf-venv/bin/python"
$big = "--categories bbh,mmlu_pro,math_bench,code_creation,arc --limit 50 --modes cot --seed 999 --difficulty hard --max-new-tokens 16384"
$disj = "--categories disjunctive --modes symbolic --limit 50 --seed 999 --max-new-tokens 8192"
$chain = "$py -u $e --model $m --quant 4bit $big --batch-size 2 --resume --out $r/qwen35_base_big.jsonl && " +
         "$py -u $e --model $m --quant 4bit $disj --batch-size 2 --resume --out $r/qwen35_base_disj.jsonl && " +
         "$py -u $e --model $m --quant 4bit --adapter $a $big --batch-size 2 --resume --out $r/qwen35_adapter_big.jsonl && " +
         "$py -u $e --model $m --quant 4bit --adapter $a $disj --batch-size 2 --resume --out $r/qwen35_adapter_disj.jsonl"
$checkPy = Join-Path $root "check_eval_done.py"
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