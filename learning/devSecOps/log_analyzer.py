from pathlib import Path

class BaseLogAnalyzer:
    def __init__(self, file_name):
        self._file = Path(file_name)
        if not self._file.exists():
            raise FileNotFoundError(f"File not found {file_name}")
        self._total_lines = 0
        self._error_count = 0

    def analyze(self):
        try:
            with self._file.open("r", encoding="utf-8") as file:
                for line in file: 
                    self._total_lines += 1
                    if "error" in line.lower():
                        self._error_count += 1
        except PermissionError:
            print(f"Permission error: cannot read {self.__file}")
        except OSError as error:
            print(f"Operation error: cannot perform operation {error}")
    
    def get_summary(self):
        return self._total_lines, self._error_count


class SecurityLogAnalyzer(BaseLogAnalyzer):
    def __init__(self, file_name):
        super().__init__(file_name)
        self.__login_error = 0

    def analyze(self):
        try:
            with self._file.open("r", encoding="utf-8") as file:
                for line in file:
                    self._total_lines += 1
                    if "error" in line.lower():
                        self._error_count += 1
                    if "failed login attempt" in line.lower():
                        self.__login_error += 1
        except PermissionError:
            print(f"Permission error: cannot read {self.__file}")
        except OSError as error:
            print(f"Operation error: cannot perform operation {error}")

    def get_summary(self):
        return self._total_lines, self._error_count, self.__login_error


class LogAnalyzer:
    def __init__(self, file_name):
        self.__file = Path(file_name)
        if not self.__file.exists():
            raise FileNotFoundError(f"File not found {file_name}")
        self.__total_lines = 0
        self.__error_count = 0

    def analyze(self):
        try:
            with self.__file.open("r", encoding="utf-8") as file:
                for line in file:
                    self.__total_lines += 1
                    if "error" in line.lower():
                        self.__error_count += 1
        except PermissionError:
            print(f"Permission error: cannot read {self.__file}")
        except OSError as error:
            print(f"Operation error: cannot perform operation {error}")

    def get_summary(self):
        return self.__total_lines, self.__error_count

try:
    application_analyzer = LogAnalyzer("logs/application.log")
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
