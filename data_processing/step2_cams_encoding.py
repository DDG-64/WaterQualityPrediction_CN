"""
Step 2: Fix CAMS CSV file encodings.

Detects the encoding of each CAMS CSV file and converts to UTF-8-SIG
for consistent downstream processing.
"""

import os
import argparse
import logging

import chardet

logger = logging.getLogger(__name__)


def detect_file_encoding(file_path, sample_size=1024):
    """Detect file encoding using chardet."""
    with open(file_path, "rb") as f:
        raw_data = f.read(sample_size)
        result = chardet.detect(raw_data)
        return result["encoding"]


def convert_to_utf8_sig(file_path, output_path, original_encoding):
    """Convert a file from its original encoding to UTF-8-SIG."""
    with open(file_path, "r", encoding=original_encoding) as f:
        content = f.read()
    with open(output_path, "w", encoding="utf-8-sig") as f:
        f.write(content)


def main(input_folder, output_folder):
    """Detect and convert all CSV files in a folder to UTF-8-SIG."""
    os.makedirs(output_folder, exist_ok=True)

    for file_name in os.listdir(input_folder):
        if file_name.endswith(".csv"):
            file_path = os.path.join(input_folder, file_name)
            encoding = detect_file_encoding(file_path)

            output_path = os.path.join(output_folder, file_name)
            convert_to_utf8_sig(file_path, output_path, encoding)
            logger.info("Converted %s (%s -> UTF-8-SIG)", file_name, encoding)

    logger.info("All files converted to UTF-8-SIG in: %s", output_folder)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Step 2: Fix CAMS CSV file encodings to UTF-8-SIG."
    )
    parser.add_argument("--input-folder", required=True, help="Folder with raw CAMS CSVs.")
    parser.add_argument("--output-folder", required=True, help="Output folder for converted CSVs.")
    return parser.parse_args()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    args = parse_args()
    main(args.input_folder, args.output_folder)
