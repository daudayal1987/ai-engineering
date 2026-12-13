import subprocess 
import logging
from pathlib import Path

Path("logs").mkdir(parents=True,exist_ok=True)

logging.basicConfig(
    filename="logs/system_health.log",
    level=logging.DEBUG,
    format="%(asctime)s - %(levelname)s - %(message)s"
)


def run_command(command):
    logging.info(f"Executing command: {command}")
    try:
        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            check=True,
            timeout=10
        )
        return result.stdout
    except subprocess.CalledProcessError:
        logging.exception("Command execution failed")
        raise
    except subprocess.TimeoutExpired:
        logging.exception("Command timed out")
        raise
    except FileNotFoundError:
        logging.exception("Command not found")
        raise



def main():
    commands = [
            ("Disk Usage", ["df", "-h"]),
            ("Memory Usage", ["free", "-h"])
    ]

    logging.info("----System Check---")

    for (title, cmd) in commands:
        logging.info(f"Checking: {title}")
        try:
            output = run_command(cmd)
            logging.info(f"Output: {output}")
            logging.info(f"{title} completed successfully")
        except Exception as error:
            logging.error(f"{title} failed: {error}")

if __name__ == "__main__":
    main()
    
