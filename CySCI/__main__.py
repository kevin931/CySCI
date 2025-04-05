import argparse
from typing import Any

def main(aruments: dict[str, Any]):
    pass

class _Arguments():
    # This class parses command line arguments.
    def __init__(self) -> None:
        self.parser = argparse.ArgumentParser(description="Command Line Arguments")
        self.parser.add_argument("-o", "--out", action="store",
                                 help="The output directory to save the results.")
        self.parser.add_argument("--verbose", action="store_true",
                                 help="Whether to run in verbose mode")
        
        
    def parse(self, args=None) -> dict[str, Any]:
        # Parse arguments
        arguments = self.parser.parse_args(args)
        arguments = vars(arguments)

        return arguments


if __name__ == "__main__":
    arguments = _Arguments().parse()
    main(arguments)