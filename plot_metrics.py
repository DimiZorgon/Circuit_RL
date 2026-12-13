import json
import matplotlib.pyplot as plt

def main():
    # 1. Charger les données du fichier JSON
    try:
        with open("fitness_history.json", "r") as f:
            data = json.load(f)
    except FileNotFoundError:
        print("Erreur : Le fichier 'fitness_history.json' n'a pas été trouvé.")
        return

    # 2. Préparer les listes pour le temps
    time_generations = []
    best_times = []

    for entry in data:
        gen = entry["generation"]
        # On ne récupère que les générations où une voiture a fini la course
        if entry.get("best_time_sec") is not None:
            time_generations.append(gen)
            best_times.append(entry["best_time_sec"])

    if not time_generations:
        print("Aucun temps enregistré pour le moment. Laisse l'IA finir au moins une course !")
        return

    # 3. Création du graphique unique
    fig, ax = plt.subplots(figsize=(10, 6))

    # Tracé de la courbe
    ax.plot(time_generations, best_times, color='forestgreen', marker='s', linestyle='-', linewidth=2, markersize=5)
    
    # 🔎 AUTO-ZOOM DU TEMPS : On coupe les temps excessivement longs du début
    if len(best_times) > 5:
        record_absolu = min(best_times)
        # On fixe la limite haute à +20% du meilleur temps
        limite_haute = record_absolu * 1.20 
        ax.set_ylim(record_absolu * 0.98, limite_haute)
        
    # Esthétique du graphique
    ax.set_title("Évolution du Record de Temps (3 tours)", fontsize=16, fontweight='bold')
    ax.set_xlabel("Génération", fontsize=12)
    ax.set_ylabel("Temps (Secondes)", fontsize=12)
    ax.grid(True, linestyle='--', alpha=0.7)

    # Ajustement et affichage
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    main()