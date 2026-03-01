class Config:
    DATA_PATH = "AppGallery.csv"
    TEST_SIZE = 0.20
    RANDOM_STATE = 0
    N_ESTIMATORS = 1000
    MAX_FEATURES = 5000
    MIN_SAMPLES_PER_CLASS = 3
    
    LABEL_COLUMNS = ['type2', 'type3', 'type4']
    TEXT_COLUMN = 'x'
    
    TRANSLATION_MODEL = 'Helsinki-NLP/opus-mt-mul-en'
    STANZA_LANG = 'en'
