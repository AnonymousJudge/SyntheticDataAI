import matplotlib.pyplot as plt

# Daten
x = [1, 2, 3]

sensor1_true = [1, 10, 10]
sensor1_pred = [1, 1, 1]

sensor2_true = [100, 10, 100]
sensor2_pred = [91, 10, 91]

# Skalierte Daten
sensor1_true_scaled = [0.1, 1.0, 1.0]
sensor1_pred_scaled = [0.1, 0.1, 0.1]

sensor2_true_scaled = [1.0, 0.01, 1.0]
sensor2_pred_scaled = [0.91, 0.01, 0.91]


def plot_sensors(
    s1_true,
    s1_pred,
    s2_true,
    s2_pred,
    title
):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    # Gemeinsame Farben
    true_color = "tab:blue"
    pred_color = "tab:orange"

    # Sensor 1
    axes[0].plot(
        x, s1_true,
        marker="o",
        color=true_color,
        label="Ist-Wert"
    )
    axes[0].plot(
        x, s1_pred,
        marker="s",
        linestyle="--",
        color=pred_color,
        label="Vorhersage"
    )
    axes[0].set_title("Sensor 1")
    axes[0].set_xlabel("Messpunkt")
    axes[0].set_ylabel("Wert")
    axes[0].grid(True)

    # Sensor 2
    axes[1].plot(
        x, s2_true,
        marker="o",
        color=true_color,
        label="Ist-Wert"
    )
    axes[1].plot(
        x, s2_pred,
        marker="s",
        linestyle="--",
        color=pred_color,
        label="Vorhersage"
    )
    axes[1].set_title("Sensor 2")
    axes[1].set_xlabel("Messpunkt")
    axes[1].grid(True)

    # Gemeinsame Legende
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2)

    fig.suptitle(title)
    fig.tight_layout()
    fig.subplots_adjust(top=0.82)

    axes[0].set_ylim(0, 1.05)
    axes[1].set_ylim(0, 1.05)

    plt.show()


# Originalwerte
plot_sensors(
    sensor1_true,
    sensor1_pred,
    sensor2_true,
    sensor2_pred,
    ""
)

# Skalierte Werte
plot_sensors(
    sensor1_true_scaled,
    sensor1_pred_scaled,
    sensor2_true_scaled,
    sensor2_pred_scaled,
    ""
)