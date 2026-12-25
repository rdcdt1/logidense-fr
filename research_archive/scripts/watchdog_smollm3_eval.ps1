# Watchdog for the SmolLM3-3B eval chain (fast dense base, batch 8).
# Restarts the 4-stage chain with --resume on any death until all files complete.
# Holds Windows sleep off. Launch AFTER SmolLM3 training finishes (GPU exclusive).
Add-Type -Namespace Native -Name Kernel32 -MemberDefinition @'
[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint esFlags);
'@
$root = "C:\Users\Iphone\logidense-fr"
$log = Join-Path $root "results\smollm3_eval_watchdog.log"
$m = "/home/rdcdt/models/SmolLM3-3B"
$e = "/mnt/c/Users/Iphone/logidense-fr/run_eval_wsl.py"
$r = "/mnt/c/Users/Iphone/logidense-fr/results"
$a = "/mnt/c/Users/Iphone/logidense-fr/adapters/smollm3_coding_ood"
$py = "~/ldf-venv/bin/python"
$big = "--categories bbh,mmlu_pro,math_bench,code_creation,arc --limit 50 --modes cot --seed 999 --difficulty hard --max-new-tokens 16384"
$disj = "--categories disjunctive --modes symbolic --limit 50 --seed 999 --max-new-tokens 8192"
$chain = "$py -u $e --model $m --quant 4bit $big --batch-size 4 --resume --out $r/smollm3_base_big.jsonl && " +
         "$py -u $e --model $m --quant 4bit $disj --batch-size 4 --resume --out $r/smollm3_base_disj.jsonl && " +
         "$py -u $e --model $m --quant 4bit --adapter $a $big --batch-size 4 --resume --out $r/smollm3_adapter_big.jsonl && " +
         "$py -u $e --model $m --quant 4bit --adapter $a $disj --batch-size 4 --resume --out $r/smollm3_adapter_disj.jsonl"
$checkPy = Join-Path $root "check_smollm3_done.py"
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