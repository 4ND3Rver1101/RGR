
from data_loader import load_dataset
from model import build_model
from evaluation import evaluate_model
from config import DATA_FILE, TARGET_CLASSES, TEST_SIZE, RANDOM_STATE


def main():
    # 1. Завантаження та підготовка даних
    X_train, X_test, y_train, y_test, class_names = load_dataset(
        DATA_FILE,
        target_classes=TARGET_CLASSES,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE
    )

    print("Дані успішно завантажено.")
    print(f"Класи: {', '.join(class_names)}")
    print(f"Навчальна вибірка: {len(X_train)} записів")
    print(f"Тестова вибірка: {len(X_test)} записів")
    print(f"Кількість вхідних характеристик: {X_train.shape[1]}")

    # 2. Створення нейромережі
    model = build_model()

    print("\nНейромережу створено.")
    print("Архітектура: 20 -> 50 -> 25 -> 2")

    # 3. Навчання нейромережі
    print("\nПочаток навчання...")
    model.fit(X_train, y_train)
    print("Навчання завершено.")

    # 4. Перевірка нейромережі
    predictions = model.predict(X_test)

    # 5. Виведення результатів
    print("\n========== РЕЗУЛЬТАТИ ==========")

    evaluate_model(
        y_test,
        predictions,
        class_names
    )

    print("\nКількість ітерацій навчання:", model[-1].n_iter_)
    print("\nРоботу програми завершено.")


if __name__ == "__main__":
    main()
