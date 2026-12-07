from networks.model32 import AdversarialModel as AdversarialModel32
from networks.model64 import AdversarialModel as AdversarialModel64


def get_model(name, img_height=32):
    if img_height == 64:
        all_models = {
            'adversarial_model': AdversarialModel64
        }
    else:
        all_models = {
            'adversarial_model': AdversarialModel32
        }
    return all_models[name]

