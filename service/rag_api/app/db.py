import os 
from sqlmodel import SQLModel, create_engine, Session 
from .settings import get_settings
import logging 

logger = logging.getLogger()
logging.basicConfig(level=logging.INFO)


setting = get_settings()
engine = create_engine(setting.database_url, pool_pre_ping=True)
def get_session():
    with Session(engine) as session:
        yield session 


        


