import logging
import logging.handlers
import multiprocessing
import os
import time
from typing import Optional, Any

class LoggingService:
    _listener: Optional[logging.handlers.QueueListener] = None
    _manager: Optional[Any] = None
    _log_queue: Optional[Any] = None

    @staticmethod
    def purge_old_logs(log_dir: str, retention_days: int = 30) -> int:
        if not os.path.exists(log_dir):
            return 0
        cutoff = time.time() - (retention_days * 86400)
        purged = 0
        for fn in os.listdir(log_dir):
            if ".log" not in fn:
                continue
            fp = os.path.join(log_dir, fn)
            try:
                if os.path.isfile(fp) and os.path.getmtime(fp) < cutoff:
                    os.remove(fp)
                    purged += 1
            except OSError:
                continue
        return purged

    @classmethod
    def setup_main_logger(
        cls,
        log_dir: str = "./logs",
        log_filename: str = "z0s0.log",
        retention_days: int = 30
    ) -> Any:
        os.makedirs(log_dir, exist_ok=True)
        purged_count = cls.purge_old_logs(log_dir, retention_days=retention_days)

        fmt = logging.Formatter(
            "%(asctime)s | %(levelname)-8s | [%(processName)s] %(name)s: %(message)s",
            "%Y-%m-%d %H:%M:%S"
        )
        fh = logging.handlers.TimedRotatingFileHandler(
            os.path.join(log_dir, log_filename),
            when="midnight",
            backupCount=retention_days,
            encoding="utf-8"
        )
        fh.setLevel(logging.INFO)
        fh.setFormatter(fmt)

        ch = logging.StreamHandler()
        ch.setLevel(logging.INFO)
        ch.setFormatter(fmt)

        cls._manager = multiprocessing.Manager()
        cls._log_queue = cls._manager.Queue()
        cls._listener = logging.handlers.QueueListener(
            cls._log_queue, fh, ch, respect_handler_level=True
        )
        cls._listener.start()
        cls.configure_worker_logger(cls._log_queue)

        if purged_count > 0:
            logging.getLogger("LoggingService").info(
                f"Purged {purged_count} log file(s) older than {retention_days} days."
            )
        return cls._log_queue

    @staticmethod
    def configure_worker_logger(log_queue: Any) -> None:
        root = logging.getLogger()
        root.setLevel(logging.INFO)
        root.handlers.clear()
        root.addHandler(logging.handlers.QueueHandler(log_queue))

    @staticmethod
    def get_logger(name: str) -> logging.Logger:
        return logging.getLogger(name)

    @classmethod
    def shutdown(cls) -> None:
        if cls._listener is not None:
            cls._listener.stop()
            cls._listener = None
        if cls._manager is not None:
            cls._manager.shutdown()
            cls._manager = None
