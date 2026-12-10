from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from config import HIDDEN_LAYERS, MAX_ITERATIONS, RANDOM_STATE

def build_model():
    # Масштабування ознак + багатошаровий перцептрон
    return make_pipeline(
        StandardScaler(),
        MLPClassifier(
            hidden_layer_sizes=HIDDEN_LAYERS,
            activation="relu",
            solver="adam",
            alpha=0.001,
            max_iter=MAX_ITERATIONS,
            random_state=RANDOM_STATE,
        ),
    )
