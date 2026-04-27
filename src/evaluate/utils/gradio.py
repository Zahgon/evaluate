import json
import os
import re
import sys
from pathlib import Path

import numpy as np
from datasets import Value

from .logging import get_logger


logger = get_logger(__name__)

REGEX_YAML_BLOCK = re.compile(r"---[\n\r]+([\S\s]*?)[\n\r]+---[\n\r]")


def infer_gradio_input_types(feature_types):
    """
    Maps metric feature types to input types for gradio Dataframes:
        - float/int -> numbers
        - string -> strings
        - any other -> json
    Note that json is not a native gradio type but will be treated as string that
    is then parsed as a json.
    """
    pass


def json_to_string_type(input_types):
    """Maps json input type to str."""
    pass


def parse_readme(filepath):
    """Parses a repositories README and removes"""
    pass


def parse_gradio_data(data, input_types):
    """Parses data from gradio Dataframe for use in metric."""
    pass


def parse_test_cases(test_cases, feature_names, input_types):
    """
    Parses test cases to be used in gradio Dataframe. Note that an apostrophe is added
    to strings to follow the format in json.
    """
    pass


def launch_gradio_widget(metric):
    """Launches `metric` widget with Gradio."""
    pass
