РГР, варіант 2

Структура:
- main.py          //запуск скрипта
- config.py        //налаштування та класи варіанта
- data_loader.py   //завантаження, фільтрація і поділ CSV
- model.py         //створення нейронної мережі
- evaluation.py    //оцінювання та збереження матриці відповідностей
- vowels_hard.csv  //і да, попередньо в папку треба засунути таблицю
- ще хотів вимахнутись і зробити README в .md форматі, але не вийшло)

Запуск:
1. Виконати: pip install -r requirements.txt
2. Виконати: python main.py

Після запуску з'явиться папка results з файлами:
- confusion_matrix.png
- confusion_matrix.csv
- report.txt
- predictions.csv