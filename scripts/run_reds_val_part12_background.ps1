$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath 'D:\dddownloaddd\CV\project'
New-Item -ItemType Directory -Path results/reds_val_part12 -Force | Out-Null
$statusFile = 'results/reds_val_part12/background_status.json'
try {
    @{complete=$false; stage='downloading'; started_at=(Get-Date -Format o)} | ConvertTo-Json | Set-Content -LiteralPath $statusFile -Encoding utf8
    & '.venv/Scripts/python.exe' 'scripts/prepare_reds_val_part12.py' *> 'tmp/reds_val_part12_download.log'
    if ($LASTEXITCODE -ne 0) { throw 'Dataset download/verification failed; see tmp/reds_val_part12_download.log' }
    @{complete=$false; stage='evaluating'; updated_at=(Get-Date -Format o)} | ConvertTo-Json | Set-Content -LiteralPath $statusFile -Encoding utf8
    & '.venv/Scripts/python.exe' 'scripts/run_reds_val_part12.py' *> 'tmp/reds_val_part12_evaluation.log'
    if ($LASTEXITCODE -ne 0) { throw 'Evaluation failed; see tmp/reds_val_part12_evaluation.log and error.json' }
    @{complete=$true; stage='finished'; completed_at=(Get-Date -Format o)} | ConvertTo-Json | Set-Content -LiteralPath $statusFile -Encoding utf8
    $statusPath = 'PROJECT_STATUS.md'
    $text = Get-Content -LiteralPath $statusPath -Raw -Encoding utf8
    $text = $text.Replace('启动官方validation全部30序列固定7连续帧','后台已完成官方validation全部30序列固定7连续帧')
    Set-Content -LiteralPath $statusPath -Value $text -Encoding utf8
} catch {
    @{complete=$false; stage='failed'; error=$_.Exception.Message; time=(Get-Date -Format o)} | ConvertTo-Json | Set-Content -LiteralPath $statusFile -Encoding utf8
}
