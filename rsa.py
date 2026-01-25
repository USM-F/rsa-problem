import logging
import argparse
from pathlib import Path

import json


def setup_logger(log_level="INFO"):
    """Setup logger for whole project and return logger for main."""
    level = getattr(logging, log_level)
    logging.basicConfig(level=level)
    return logging.getLogger("rsa")


def main():
    parser = argparse.ArgumentParser(
        prog="RSA problem solver",
        formatter_class=argparse.RawTextHelpFormatter,
        description="Project CLI description.",
    )

    # Action
    parser.add_argument(
        "command", type=str, choices=["solve"], help="Command to execute."
    )

    # Required parameters
    parser.add_argument(
        "--input", type=str, required=True, help="Path to the input data."
    )

    # Optional parameters
    parser.add_argument(
        "--output", type=str, default="output/", help="Path to the output directory."
    )
    parser.add_argument(
        "--log-level",
        type=str,
        choices=["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"],
        default="INFO",
        help="Verbosity level.",
    )

    args = parser.parse_args()

    logger = setup_logger(args.log_level)

    input_data = Path(args.input)
    output_dir = Path(args.output)

    if not input_data.exists():
        logger.info(f"Input data path '{input_data}' does not exist.")

    if args.action == "solve":
        logger.info(f"Problem solving...")

        if not output_dir.exists():
            logger.info(
                f"Output directory '{output_dir}' does not exist. Creating it..."
            )
            output_dir.mkdir(parents=True, exist_ok=True)

        # TODO: call solver code.

        problem = Problem()

        solution = problem.solve(input_data)

        logger.info(solution)

        with open(output_dir / "output.json", "w+") as output_file:
            json.dump(solution, output_file)

        logger.info(f"Problem is solved and solution is uploaded!")

    else:
        logger.error("Unknown command!")


if __name__ == "__main__":
    main()
