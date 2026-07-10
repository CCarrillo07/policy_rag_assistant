import logging

def setup_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        handlers=[
            logging.StreamHandler()
        ],
        force=True,
    )
    
    logging.getLogger("httpx").setLevel(logging.WARNING)