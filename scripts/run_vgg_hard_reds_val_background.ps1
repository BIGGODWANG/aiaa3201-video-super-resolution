$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath 'D:\dddownloaddd\CV\project'
New-Item -ItemType Directory -Path results/vgg_hard_reds_val_v2 -Force | Out-Null
$statusPath = 'results/vgg_hard_reds_val_v2/background_status.json'
try {
    @{complete=$false; stage='running'; started_at=(Get-Date -Format o)} | ConvertTo-Json | Set-Content -LiteralPath $statusPath -Encoding utf8
    & '.venv/Scripts/python.exe' 'scripts/evaluate_vgg_hard_reds_val.py' *> 'tmp/vgg_hard_reds_val_v2.log'
    if ($LASTEXITCODE -ne 0) { throw 'Evaluation failed; inspect error.json and tmp/vgg_hard_reds_val_v2.log' }
    @{complete=$true; stage='finished'; completed_at=(Get-Date -Format o)} | ConvertTo-Json | Set-Content -LiteralPath $statusPath -Encoding utf8
    $projectText = Get-Content -LiteralPath PROJECT_STATUS.md -Raw -Encoding utf8
    $projectText = $projectText.Replace('启动VGG硬选择v2在官方REDS validation既有30段各7连续帧共210目标/180相邻对后台评估','VGG硬选择v2已完成官方REDS validation既有30段各7连续帧共210目标/180相邻对后台评估')
    Set-Content -LiteralPath PROJECT_STATUS.md -Value $projectText -Encoding utf8
} catch {
    @{complete=$false; stage='failed'; error=$_.Exception.Message; time=(Get-Date -Format o)} | ConvertTo-Json | Set-Content -LiteralPath $statusPath -Encoding utf8
}
