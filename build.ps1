$d = $PSScriptRoot; $outDir = Split-Path $d -Parent
$csv = [IO.File]::ReadAllText("$(Split-Path $outDir -Parent)\data\Return Data.csv") -replace "`r`n","`n"
$tpl = [IO.File]::ReadAllText("$d\app_v2.html"); $eng = [IO.File]::ReadAllText("$d\engine.js")
$base = $tpl.Replace('{{ENGINE}}', $eng).Replace('{{EXAMPLE}}', $csv.TrimEnd())
$base = '<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1,viewport-fit=cover"><style>body{margin:0}img{max-width:100%}[hidden]{display:none!important}</style></head><body>' + "`n" + $base + "`n</body></html>`n"
$enc = New-Object System.Text.UTF8Encoding($false)
[IO.File]::WriteAllText("$outDir\delta-force-cvar-model.html", $base.Replace('{{TITLE}}','CVaR Model for Delta Air Lines').Replace('{{VARIANT}}','reported'), $enc)
py "$d\make_logo_copy.py" "$outDir\delta-force-cvar-model.html" "$outDir\logos" "$outDir\delta-force-cvar-model-with-logos.html"
"built"
