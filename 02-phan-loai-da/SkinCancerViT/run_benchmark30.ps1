# Runs the six models sequentially. Does not launch anything until invoked.
$ErrorActionPreference = 'Stop'
& "$PSScriptRoot\benchmark.ps1" --epochs 30 --skip-completed @args
