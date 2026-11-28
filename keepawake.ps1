# Holds Windows sleep off while WSL GPU jobs run (WSL cannot call
# SetThreadExecutionState itself). Stop this process to release.
Add-Type -Namespace Native -Name Kernel32 -MemberDefinition @'
[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint esFlags);
'@
# ES_CONTINUOUS | ES_SYSTEM_REQUIRED. PS 5.1 parses 0x80000001 as a negative
# int32 and refuses the uint cast; the L suffix makes it a long first.
$flags = [uint32]0x80000001L
while ($true) {
  $prev = [Native.Kernel32]::SetThreadExecutionState($flags)
  if ($prev -eq 0) { Write-Warning "SetThreadExecutionState failed" }
  Start-Sleep -Seconds 60
}