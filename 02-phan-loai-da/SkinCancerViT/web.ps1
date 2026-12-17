$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
$env:HF_HOME = Join-Path $PSScriptRoot '.cache\huggingface'
$env:HF_HUB_OFFLINE = '1'
$env:GRADIO_ANALYTICS_ENABLED = 'False'
$env:PYTHONUNBUFFERED = '1'
& "$PSScriptRoot\.venv\Scripts\python.exe" -u -m skincancer_vit.gradio_app
exit $LASTEXITCODE
