import logging

def get_logger():
    logger = logging.getLogger('RagSteam')
    logger.setLevel(logging.DEBUG)
    formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    return logger