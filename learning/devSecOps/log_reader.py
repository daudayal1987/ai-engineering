import sys
from pathlib import Path

log_file = Path("logs/application.log")

if not log_file.exists():
	sys.exit(f"{logFile.name} not exists")

try:
    with log_file.open("r", encoding="utf-8") as file:
        line_count = 0
        error_lines = []

        for line in file:
            line_count += 1
            if "error" in line.lower():
                error_lines.append(line.strip())

        print("Application log Analyzer")
        print("------------------------")
        print(f"Total Lines: {line_count}")
        print(f"Error Count: {len(error_lines)}")
        print("")
        print("Error Entries:")
        for err_line in error_lines:
            print(err_line)

except PermissionError:
    sys.exit("Permission denied, cannot read the log file")
except OSError as err:
    sys.exit(f"File operation failed: {err}")
