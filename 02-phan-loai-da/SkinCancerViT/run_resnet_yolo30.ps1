$ErrorActionPreference = 'Stop'
& "$PSScriptRoot\benchmark.ps1" --models resnet50 yolo26n_cls --epochs 30 --output-dir results/resnet_yolo30 --skip-completed @args
