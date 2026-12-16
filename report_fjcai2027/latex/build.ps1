$ErrorActionPreference = 'Stop'
Push-Location $PSScriptRoot
try {
    New-Item -ItemType Directory -Path '.build' -Force | Out-Null
    if (Test-Path -LiteralPath 'C:/Windows/Fonts/times.ttf') {
        New-Item -ItemType Directory -Path 'fonts' -Force | Out-Null
        foreach ($fontFile in @('times.ttf', 'timesbd.ttf', 'timesi.ttf', 'timesbi.ttf')) {
            Copy-Item -LiteralPath (Join-Path 'C:/Windows/Fonts' $fontFile) -Destination (Join-Path 'fonts' $fontFile)
        }
    }
    if (Get-Command tectonic -ErrorAction SilentlyContinue) {
        & tectonic -X compile main.tex --outdir .build --keep-logs
        if ($LASTEXITCODE -ne 0) { throw 'Tectonic compilation failed.' }
    } elseif (Get-Command xelatex -ErrorAction SilentlyContinue) {
        foreach ($pass in 1..2) {
            & xelatex -interaction=nonstopmode -halt-on-error -output-directory=.build main.tex
            if ($LASTEXITCODE -ne 0) { throw 'XeLaTeX compilation failed.' }
        }
    } else {
        throw 'Install Tectonic or XeLaTeX and add it to PATH.'
    }
    Write-Output ('PDF saved to ' + (Join-Path $PSScriptRoot '.build/main.pdf'))
} finally {
    Pop-Location
}
