<#
.SYNOPSIS
  Signs BrainTumorDetector_v2.0_Setup.exe with a Code Signing Certificate (OV/EV for production,
  or a local self-signed test certificate for university/internal PCs).
#>
param(
    [string]$ExePath = "C:\Download\brain_tumor\releases\v2_dist\BrainTumorDetector_v2.0_Setup.exe",
    [string]$PfxPath = "",
    [string]$PfxPassword = "",
    [switch]$CreateSelfSignedTestCert
)

$ErrorActionPreference = "Stop"

if (-not (Test-Path $ExePath)) {
    throw "Installer not found at: $ExePath"
}

if ($CreateSelfSignedTestCert) {
    $cert = New-SelfSignedCertificate `
        -Type CodeSigningCert `
        -Subject "CN=BrainTumorDetector University Research" `
        -CertStoreLocation "Cert:\CurrentUser\My" `
        -NotAfter (Get-Date).AddYears(3)
    Set-AuthenticodeSignature -FilePath $ExePath -Certificate $cert -HashAlgorithm SHA256
    Write-Host "[OK] Signed with self-signed test certificate: $($cert.Thumbprint)"
    Write-Host "Tip: For zero SmartScreen warnings on public PCs, use an OV/EV certificate from DigiCert/Sectigo/SSL.com."
    exit 0
}

if ($PfxPath -and (Test-Path $PfxPath)) {
    $secPwd = ConvertTo-SecureString -String $PfxPassword -Force -AsPlainText
    $cert = New-Object System.Security.Cryptography.X509Certificates.X509Certificate2($PfxPath, $secPwd)
    Set-AuthenticodeSignature `
        -FilePath $ExePath `
        -Certificate $cert `
        -HashAlgorithm SHA256 `
        -TimestampServer "http://timestamp.digicert.com"
    Write-Host "[OK] Signed with production PFX certificate + RFC3161 timestamp."
} else {
    Write-Host "Usage:"
    Write-Host "  Self-signed test: .\sign-windows-setup.ps1 -CreateSelfSignedTestCert"
    Write-Host "  Production PFX:   .\sign-windows-setup.ps1 -PfxPath cert.pfx -PfxPassword 'SECRET'"
}
