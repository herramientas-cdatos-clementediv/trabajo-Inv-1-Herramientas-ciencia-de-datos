# Compila el informe con XeLaTeX (dos pasadas). Uso, desde esta carpeta:  pwsh -File compilar.ps1
# Si MiKTeX quedó configurado con una carpeta de instalación antigua, definir antes, solo para la sesión:
#   $env:MIKTEX_USERINSTALL = "<carpeta raíz de MiKTeX>"
# --disable-installer hace que un paquete faltante produzca un error en vez de un diálogo de instalación.
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
foreach ($pasada in 1..2) {
    $p = Start-Process -FilePath "xelatex" -NoNewWindow -PassThru `
        -ArgumentList "--disable-installer", "-interaction=nonstopmode", "-halt-on-error", "proyecto_final.tex" `
        -RedirectStandardOutput "$env:TEMP\xelatex_salida.txt" -RedirectStandardError "$env:TEMP\xelatex_error.txt"
    if (-not $p.WaitForExit(600000)) { Stop-Process -Id $p.Id -Force; throw "xelatex no terminó en 10 min" }
    if ($p.ExitCode -ne 0) { Get-Content proyecto_final.log -Tail 30; throw "xelatex falló en la pasada $pasada" }
}
Copy-Item proyecto_final.pdf ..\proyecto_final.pdf -Force
Write-Output "PDF copiado a informes/proyecto_final.pdf"
