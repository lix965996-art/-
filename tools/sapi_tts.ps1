param(
    [Parameter(Mandatory=$true)][string]$OutFile,
    [string]$Voice = "",
    [int]$Rate = 0
)
$ErrorActionPreference = "Stop"
Add-Type -AssemblyName System.Speech
$synth = New-Object System.Speech.Synthesis.SpeechSynthesizer
if ($Voice -ne "") {
    try { $synth.SelectVoice($Voice) } catch { Write-Warning "Voice $Voice not found, using default." }
}
$synth.Rate = $Rate
$text = $env:SAPI_TEXT
$synth.SetOutputToWaveFile($OutFile)
$synth.Speak($text)
$synth.Dispose()
