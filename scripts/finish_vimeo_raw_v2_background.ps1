$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath 'D:\dddownloaddd\CV\project'
$jobRoot = 'results/vimeo_tecogan_raw_v2'
try {
    $deadline = (Get-Date).AddHours(3)
    while ($true) {
        $meta = Get-Content -LiteralPath "$jobRoot/environment.json" -Raw | ConvertFrom-Json
        if ($meta.complete) { break }
        if ((Get-Date) -gt $deadline) { throw 'Background evaluation exceeded three hours; existing results preserved.' }
        Start-Sleep -Seconds 15
    }
    & '.venv/Scripts/python.exe' 'scripts/update_vimeo_raw_v2_report.py' *> 'tmp/vimeo_raw_v2_report_update.log'
    if ($LASTEXITCODE -ne 0) { throw 'Result verification/report source update failed; see update log.' }
    Push-Location -LiteralPath report
    try {
        & pdflatex -interaction=nonstopmode -halt-on-error main.tex *> '../tmp/vimeo_raw_v2_en_build.log'
        if ($LASTEXITCODE -ne 0) { throw 'English build failed' }
        & pdflatex -interaction=nonstopmode -halt-on-error main.tex *> '../tmp/vimeo_raw_v2_en_build.log'
        if ($LASTEXITCODE -ne 0) { throw 'English second pass failed' }
        & xelatex -interaction=nonstopmode -halt-on-error main_zh.tex *> '../tmp/vimeo_raw_v2_zh_build.log'
        if ($LASTEXITCODE -ne 0) { throw 'Chinese build failed' }
        & xelatex -interaction=nonstopmode -halt-on-error main_zh.tex *> '../tmp/vimeo_raw_v2_zh_build.log'
        if ($LASTEXITCODE -ne 0) { throw 'Chinese second pass failed' }
        & xelatex -interaction=nonstopmode -halt-on-error evidence_zh.tex *> '../tmp/vimeo_raw_v2_evidence_build.log'
        if ($LASTEXITCODE -ne 0) { throw 'Evidence build failed' }
    } finally { Pop-Location }
    New-Item -ItemType Directory -Path tmp/vimeo_raw_v2_pdf_review -Force | Out-Null
    foreach ($document in @('main','main_zh','evidence_zh')) {
        & pdftoppm -scale-to 800 -png "report/$document.pdf" "tmp/vimeo_raw_v2_pdf_review/$document" *> "tmp/vimeo_raw_v2_render_$document.log"
        if ($LASTEXITCODE -ne 0) { throw "Rendering failed: $document" }
    }
    & '.venv/Scripts/python.exe' 'scripts/finalize_vimeo_raw_v2_background.py' *> 'tmp/vimeo_raw_v2_finalize.log'
    if ($LASTEXITCODE -ne 0) { throw 'Final status update failed' }
    @{complete=$true; reports_compiled=$true; pages_rendered=$true; visual_review_pending=$true; completed_at=(Get-Date -Format o)} | ConvertTo-Json | Set-Content -LiteralPath "$jobRoot/background_status.json" -Encoding utf8
} catch {
    @{complete=$false; error=$_.Exception.Message; time=(Get-Date -Format o)} | ConvertTo-Json | Set-Content -LiteralPath "$jobRoot/background_status.json" -Encoding utf8
}
