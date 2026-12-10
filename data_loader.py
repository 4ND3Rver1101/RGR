import pandas as pd
from sklearn.model_selection import train_test_split

def load_dataset(file_path, target_classes, test_size=0.25, random_state=42):
    data = pd.read_csv(file_path)

    required_columns = {"id", "vowel", "gender"}
    missing = required_columns - set(data.columns)
    if missing:
        raise ValueError(f"У CSV відсутні обов'язкові стовпці: {missing}")

    # Залишаємо тільки два класи з варіанта
    data = data[data["vowel"].isin(target_classes)].copy()

    if data.empty:
        raise ValueError(
            f"У файлі не знайдено класів {target_classes}. "
            "Перевірте назви класів у стовпці 'vowel'."
        )

    # id, цільовий клас і стать не використовуємо як вхідні ознаки.
    # Мережа класифікує голосний за акустичними характеристиками.
    X = data.drop(columns=["id", "vowel", "gender"])
    y = data["vowel"]

    # Перевірка, що всі вхідні характеристики числові
    X = X.apply(pd.to_numeric, errors="raise")

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )

    class_names = list(target_classes)
    return X_train, X_test, y_train, y_test, class_names
