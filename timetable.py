import json
from ortools.sat.python import cp_model


def generate_schedule():
    # Chargement des fichiers JSON
    try:
        with open("subjects.json", encoding="utf-8") as f:
            data_subjects = json.load(f)

        with open("rooms.json", encoding="utf-8") as f:
            data_rooms = json.load(f)

    except FileNotFoundError as err:
        print(f"Fichier manquant : {err.filename}")
        return

    model = cp_model.CpModel()

    # Dimensions temporelles
    week_days = ["Lun", "Mar", "Mer", "Jeu", "Ven", "Sam"]
    slots = list(range(1, 6))

    # Poids (priorité aux créneaux tardifs ici aussi)
    priority = {i: 2**i for i in slots}

    rooms_list = data_rooms.get("Informatique", [])

    courses = []
    teachers_set = set()
    class_levels = set()

    # Transformation des données d'entrée
    for lvl, sems in data_subjects.get("niveau", {}).items():
        class_levels.add(lvl)

        for sem in ["s1", "s2"]:
            if sem not in sems:
                continue

            for subject in sems[sem]["subjects"]:
                code = subject.get("code")
                if not code:
                    continue

                lecturer = subject.get("Course Lecturer", ["Unknown"])
                teacher = " ".join(filter(None, lecturer)).strip()

                course_id = f"{lvl}_{sem}_{code}"

                courses.append(
                    {
                        "id": course_id,
                        "label": subject["name"],
                        "code": code,
                        "teacher": teacher,
                        "level": lvl,
                        "semester": sem,
                    }
                )

                teachers_set.add(teacher)

    # Variables de décision
    decision_vars = {}

    for i, course in enumerate(courses):
        for j, room in enumerate(rooms_list):
            for d in range(len(week_days)):
                for t in slots:
                    decision_vars[(i, j, d, t)] = model.NewBoolVar(f"v_{i}_{j}_{d}_{t}")

    # -------- CONTRAINTES -------- #

    # Chaque cours placé une seule fois
    for i in range(len(courses)):
        model.Add(
            sum(
                decision_vars[(i, j, d, t)]
                for j in range(len(rooms_list))
                for d in range(len(week_days))
                for t in slots
            )
            == 1
        )

    # Une salle = un cours à un instant donné
    for j in range(len(rooms_list)):
        for d in range(len(week_days)):
            for t in slots:
                model.AddAtMostOne(
                    decision_vars[(i, j, d, t)] for i in range(len(courses))
                )

    # Contrainte enseignants
    for teacher in teachers_set:
        for d in range(len(week_days)):
            for t in slots:
                model.AddAtMostOne(
                    decision_vars[(i, j, d, t)]
                    for i, c in enumerate(courses)
                    if c["teacher"] == teacher
                    for j in range(len(rooms_list))
                )

    # Contrainte niveaux
    for lvl in class_levels:
        for d in range(len(week_days)):
            for t in slots:
                model.AddAtMostOne(
                    decision_vars[(i, j, d, t)]
                    for i, c in enumerate(courses)
                    if c["level"] == lvl
                    for j in range(len(rooms_list))
                )

    # -------- OBJECTIF -------- #
    model.Maximize(
        sum(var * priority[t] for (i, j, d, t), var in decision_vars.items())
    )

    # -------- RÉSOLUTION -------- #
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = 60

    result = solver.Solve(model)

    if result in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        print("\n✔ Emploi du temps généré\n")

        for sem in ["s1", "s2"]:
            print("=" * 40)
            print(f"SEMESTRE : {sem.upper()}")
            print("=" * 40)

            for d, day in enumerate(week_days):

                entries = [
                    (t, c, r)
                    for t in slots
                    for i, c in enumerate(courses)
                    if c["semester"] == sem
                    for j, r in enumerate(rooms_list)
                    if solver.Value(decision_vars[(i, j, d, t)]) == 1
                ]

                if not entries:
                    continue

                print(f"\n{day} :")

                for t, course, room in entries:
                    print(f"  [{t}] {course['code']} ({course['level']})")
                    print(f"      Salle {room['num']} | {course['teacher']}")

            print("\n")

    else:
        print("❌ Aucune solution trouvée.")


if __name__ == "__main__":
    generate_schedule()
