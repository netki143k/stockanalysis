cd D:\stockanalysis\stockanalysis
Get-Clipboard -Raw | Set-Content -Encoding UTF8 test_30d_and_export.py
.\.python312\python.exe test_30d_and_export.py
start docs\backtest_30d_preview.html
