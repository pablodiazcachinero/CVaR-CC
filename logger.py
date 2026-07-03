import logging
import os
from datetime import datetime
from typing import Union

import pytz


def get_logger(
    name: str,
    logs_path: str = None,
    level: Union[int, str] = "INFO",
    console: bool = True,
    console_level: Union[int, str] = "WARNING",
) -> logging.Logger:

    if name in logging.Logger.manager.loggerDict:
        return logging.getLogger(name)

    logger = logging.getLogger(name)
    logger.setLevel(level)
    logger.propagate = False

    date_str = datetime.now(pytz.timezone("Europe/Madrid")).strftime("%Y-%m-%d")

    if logs_path is None:
        os.makedirs("logs", exist_ok=True)
        logs_path = os.path.join("logs", f"{name.strip()}_{date_str}.log")
    else:
        log_dir = os.path.dirname(logs_path)
        if log_dir:
            os.makedirs(log_dir, exist_ok=True)

    file_handler = logging.FileHandler(logs_path)
    file_handler.setLevel(level)

    formatter = logging.Formatter(
        "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    )

    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    if console:
        console_handler = logging.StreamHandler()
        console_handler.setLevel(console_level)
        console_handler.setFormatter(formatter)
        logger.addHandler(console_handler)

    return logger

def format_dict_values(d: dict, decimals: int = 16) -> str:
    return ", ".join(
        f"{key}={value:.{decimals}f}"
        for key, value in d.items()
    )