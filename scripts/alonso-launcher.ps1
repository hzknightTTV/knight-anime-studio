Start-Process -FilePath 'powershell.exe' `
  -ArgumentList '-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', 'C:\Users\1\knight-anime-studio\scripts\alonso-bootstrap.ps1' `
  -WorkingDirectory 'C:\Users\1\knight-anime-studio' `
  -RedirectStandardOutput 'C:\Users\1\knight-anime-studio\bootstrap.out' `
  -RedirectStandardError 'C:\Users\1\knight-anime-studio\bootstrap.err' `
  -WindowStyle Hidden
Write-Host 'STARTED'
