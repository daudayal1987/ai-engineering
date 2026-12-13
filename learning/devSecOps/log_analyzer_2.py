from pathlib import Path

class BaseLogAnalyzer:
    def __init__(self, file_name):
        self._file = Path(file_name)
        if not self._file.exists():
            raise FileNotFoundError(f"File not found {file_name}")
        self._total_lines = 0
        self._error_count = 0

    def analyze(self):
        self._total_lines = 0
        self._error_count = 0
        self._process_lines()

    def _process_lines(self):
        try:
            with self._file.open("r", encoding="utf-8") as file:
                for line in file:
                    self._process_line(line)
        except PermissionError:
            print(f"Permission error: cannot read {self._file}")
        except OSError as error:
            print(f"Operation error: cannot perform operation {error}")

    def _process_line(self, line):
        self._total_lines += 1
        if "error" in line.lower():
            self._error_count += 1
    
    def get_summary(self):
        return self._total_lines, self._error_count


class SecurityLogAnalyzer(BaseLogAnalyzer):
    def __init__(self, file_name):
        super().__init__(file_name)
        self.__login_error = 0

    def analyze(self):
        self.__login_error = 0
        super().analyze()
    
    def _process_lines(self):
        super()._process_lines()

    def _process_line(self, line):
        super()._process_line(line)
        if "failed login attempt" in line.lower():
            self.__login_error += 1

    def get_summary(self):
        return self._total_lines, self._error_count, self.__login_error


class ApplicationLogAnalyzer(BaseLogAnalyzer):
    def __init__(self, file_name):
        super().__init__(file_name)

try:
    application_analyzer = ApplicationLogAnalyzer("logs/application.log")
    application_analyzer.analyze()
    t, e = application_analyzer.get_summary()
    print("Application analyzer")
    print("-------------------")
    print(f"Total Lines: {t}")
    print(f"Errors: {e}")
except FileNotFoundError as error:
    print(f"{error}")

try:
    security_analyzer = SecurityLogAnalyzer("logs/security.log")
    security_analyzer.analyze()
    t, e, l = security_analyzer.get_summary()
    print("Security analyzer")
    print("-------------------")
    print(f"Total Lines: {t}")
    print(f"Errors: {e}")
    print(f"Login Errors: {l}")
except FileNotFoundError as error:
    print(f"{error}")
