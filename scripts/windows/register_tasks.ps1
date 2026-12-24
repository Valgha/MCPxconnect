# Registers (or, with -Remove, deletes) the two paper-trading tasks for the signed-in Windows user.
# No password or administrator rights needed; the user must be signed in (a locked screen is fine).
param([switch]$Remove)
$ErrorActionPreference = 'Stop'
$folder = '\MCPxconnect\'
$names = 'Futures learning (paper)', 'Shares evening (paper)'
if ($Remove) {
    foreach ($n in $names) { Unregister-ScheduledTask -TaskPath $folder -TaskName $n -Confirm:$false }
    return
}
$root = (Resolve-Path "$PSScriptRoot\..\..").Path
$python = "$root\.venv\Scripts\pythonw.exe"
if (-not (Test-Path $python)) { throw "Missing $python" }
$who = New-ScheduledTaskPrincipal -UserId "$env:USERDOMAIN\$env:USERNAME" -LogonType Interactive -RunLevel Limited
$days = 'Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday'

function Register-Job($name, $job, $trigger, $hours, $about) {
    $action = New-ScheduledTaskAction -Execute $python -Argument "`"$PSScriptRoot\trading_task.py`" $job" -WorkingDirectory $root
    $settings = New-ScheduledTaskSettingsSet -WakeToRun -StartWhenAvailable -AllowStartIfOnBatteries `
        -DontStopIfGoingOnBatteries -MultipleInstances IgnoreNew -ExecutionTimeLimit (New-TimeSpan -Hours $hours)
    Register-ScheduledTask -TaskPath $folder -TaskName $name -Action $action -Trigger $trigger `
        -Settings $settings -Principal $who -Description $about -Force | Out-Null
}

# Every 5 minutes from 09:00 to 15:10: does nothing while the bot runs, starts it again if it died.
# The first day is tomorrow, so registering during market hours doesn't begin with part of a session.
$open = New-ScheduledTaskTrigger -Weekly -DaysOfWeek $days -At (Get-Date).Date.AddDays(1).AddHours(9)
$open.Repetition = (New-ScheduledTaskTrigger -Once -At '09:00' -RepetitionInterval (New-TimeSpan -Minutes 5) `
        -RepetitionDuration (New-TimeSpan -Hours 6 -Minutes 10)).Repetition
Register-Job $names[0] 'intraday' $open 8 'Paper trading only: futures learning model, 09:10-15:20 on trading days.'
$evening = New-ScheduledTaskTrigger -Weekly -DaysOfWeek $days -At '18:00'
Register-Job $names[1] 'shares' $evening 3 'Paper trading only: evening step of the monthly share portfolios.'
Get-ScheduledTask -TaskPath $folder | Get-ScheduledTaskInfo | Select-Object TaskName, NextRunTime
