param(
    [Parameter(Mandatory = $true)]
    [int]$TrainerPid
)

$ErrorActionPreference = 'Stop'
Add-Type -Namespace Win32 -Name PowerState -MemberDefinition @'
    [System.Runtime.InteropServices.DllImport("kernel32.dll")]
    public static extern uint SetThreadExecutionState(uint flags);
'@

$continuousSystemRequired = [uint32]2147483649
$continuousOnly = [uint32]2147483648
try {
    while (Get-Process -Id $TrainerPid -ErrorAction SilentlyContinue) {
        [void][Win32.PowerState]::SetThreadExecutionState($continuousSystemRequired)
        Start-Sleep -Seconds 30
    }
}
finally {
    [void][Win32.PowerState]::SetThreadExecutionState($continuousOnly)
}
