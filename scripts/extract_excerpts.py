import pandas as pd
import numpy as np
import librosa
import soundfile as sf
from pathlib import Path
import tqdm

extracts = [
    {
        "name": "Paul",
        "session": 1,
        "path": "data/raw/Session 1/01-Couple 4006-240910_1203.txt",
    },
    {
        "name": "Renato",
        "session": 1,
        "path": "data/raw/Session 1/01-Couple 4006-240910_1326.txt",
    },
    {
        "name": "Areski",
        "session": 1,
        "path": "data/raw/Session 1/01-Couple 4006-240910_1508.txt",
    },
    {
        "name": "Félix",
        "session": 1,
        "path": "data/raw/Session 1/01-Couple 4006-240910_1643.txt",
    },
    {
        "name": "Céleste",
        "session": 1,
        "path": "data/raw/Session 1/01-Couple 4006-240910_1808.txt",
    },
    {
        "name": "SMD",
        "session": 1,
        "path": "data/raw/Session 1/01-Couple 4006-240911_0915.txt",
    },
    {
        "name": "SMD",
        "session": 1,
        "path": "data/raw/Session 1/01-Couple 4006-240911_1017.txt",
    },
    {
        "name": "Hélène",
        "session": 1,
        "path": "data/raw/Session 1/01-Couple 4006-240911_1054.txt",
    },
    {
        "name": "Clara",
        "session": 1,
        "path": "data/raw/Session 1/01-Couple 4006-240911_1208.txt",
    },
    {
        "name": "Norimi",
        "session": 1,
        "path": "data/raw/Session 1/01-Couple 4006-240911_1330.txt",
    },
    {
        "name": "Fanton",
        "session": 1,
        "path": "data/raw/Session 1/01-Couple 4006-240911_1454.txt",
    },
    {
        "name": "Lucie",
        "session": 1,
        "path": "data/raw/Session 1/01-Couple 4006-240911_1638.txt",
    },
    {
        "name": "Eugénie",
        "session": 1,
        "path": "data/raw/Session 1/01-Couple 4006-240911_1737.txt",
    },
    {
        "name": "Paul",
        "session": 2,
        "path": "data/raw/Session 2/01-Couple 4006-240918_1230.txt",
    },
    {
        "name": "SMD",
        "session": 2,
        "path": "data/raw/Session 2/01-Couple 4006-240918_1413.txt",
    },
    {
        "name": "SMD",
        "session": 2,
        "path": "data/raw/Session 2/01-Couple 4006-240918_1515.txt",
    },
    {
        "name": "Félix",
        "session": 2,
        "path": "data/raw/Session 2/01-Couple 4006-240918_1537.txt",
    },
    {
        "name": "Clara",
        "session": 2,
        "path": "data/raw/Session 2/01-Couple 4006-240918_1705.txt",
    },
    {
        "name": "Areski",
        "session": 2,
        "path": "data/raw/Session 2/01-Couple 4006-240918_1802.txt",
    },
    {
        "name": "Eugénie",
        "session": 2,
        "path": "data/raw/Session 2/01-Couple 4006-240919_0923.txt",
    },
    {
        "name": "Norimi",
        "session": 2,
        "path": "data/raw/Session 2/01-Couple 4006-240919_1031.txt",
    },
    {
        "name": "Fanton",
        "session": 2,
        "path": "data/raw/Session 2/01-Couple 4006-240919_1302.txt",
    },
    {
        "name": "Renato",
        "session": 2,
        "path": "data/raw/Session 2/01-Couple 4006-240919_1352-01.txt",
    },
    {
        "name": "Antonin",
        "session": 1,
        "path": "data/raw/Session 2/01-Couple 4006-240919_1528.txt",
    },
    {
        "name": "Hélène",
        "session": 2,
        "path": "data/raw/Session 2/01-Couple 4006-240925_1705.txt",
    },
    {
        "name": "Lucie",
        "session": 2,
        "path": "data/raw/Session 2/01-Couple 4006-240925_1813.txt",
    },
    {
        "name": "Clara",
        "session": 3,
        "path": "data/raw/Session 3/01-Couple 4006-250507_1057.csv",
    },
    {
        "name": "SMD",
        "session": 3,
        "path": "data/raw/Session 3/01-Couple 4006-250507_1403.csv",
    },
    {
        "name": "Félix",
        "session": 3,
        "path": "data/raw/Session 3/01-Couple 4006-250507_1403.csv",
    },
    {
        "name": "Norimi",
        "session": 3,
        "path": "data/raw/Session 3/01-Couple 4006-250507_1604.csv",
    },
    {
        "name": "Paul",
        "session": 3,
        "path": "data/raw/Session 3/01-Couple 4006-250507_1718.csv",
    },
    {
        "name": "Renato",
        "session": 3,
        "path": "data/raw/Session 3/01-Couple 4006-250514_0932.csv",
    },
    {
        "name": "Areski",
        "session": 3,
        "path": "data/raw/Session 3/01-Couple 4006-250514_1035.csv",
    },
    {
        "name": "Fanton",
        "session": 3,
        "path": "data/raw/Session 3/01-Couple 4006-250514_1300.csv",
    },
    {
        "name": "Victor",
        "session": 3,
        "path": "data/raw/Session 3/01-Couple 4006-250514_1406.csv",
    },
    {
        "name": "Eugénie",
        "session": 3,
        "path": "data/raw/Session 3/01-Couple 4006-250514_1520.csv",
    },
    {
        "name": "Céleste",
        "session": 3,
        "path": "data/raw/Session 3/01-250619_0933.csv",
    },
    {
        "name": "Lucie",
        "session": 3,
        "path": "data/raw/Session 3/01-250619_1030.csv",
    },
]

EXCERPTS = {
    "gamme": "scale",
}


def get_excerpts_metadata_dataset():
    dfs = []
    for extract in extracts:
        # Read each label file
        df = pd.read_csv(
            extract["path"], sep="\t", header=None, names=["start", "end", "annotation"]
        )

        df[["violin", "condition", "excerpt"]] = df["annotation"].str.split(
            ";", n=3, expand=True
        )

        # Replace extract=None with free
        df.excerpt = df.excerpt.replace({None: "free"})

        df = df.replace({"undefined": "?"})
        # df = df.replace({'?': 'free'})

        if extract["session"] != 3:
            # Set experiment condition
            df.condition = np.where(
                df.violin.isin(["A", "B", "C"]), "blind", "non-blind"
            )

        # Rename violin D and E
        df.violin = df.violin.replace({"D": "A", "E": "C"})

        # Add the path of the wav file
        df["raw_file"] = extract["path"][:-4] + ".wav"

        # Add the player and the session
        df["player"] = extract["name"]
        df["session"] = extract["session"]

        df = df.drop("annotation", axis=1)

        dfs.append(df)

    df = pd.concat(dfs, axis=0, ignore_index=True)

    df.violin = df.violin.replace({"A": "Klimke", "B": "Levaggi", "C": "Stoppani"})
    df.excerpt = df.excerpt.replace(EXCERPTS)
    df["duration"] = df["end"] - df["start"]

    df["phase"] = df["session"].map({1: 1, 2: 1, 3: 2})

    return df


def anonymize_players(df):
    # 1. Identify all unique players
    all_players = df["player"].unique()

    # 2. Isolate "SMD" and sort the others for deterministic numbering
    others = sorted([p for p in all_players if p != "SMD"])

    # 3. Create the mapping
    # SMD becomes Player 0, others start from Player 1
    mapping = {"SMD": "Player 0"}
    for i, name in enumerate(others, 1):
        mapping[name] = f"Player {i}"

    # 4. Apply the mapping
    df["player_id"] = df["player"].map(mapping)

    # 5. Keep a private key (optional but recommended)
    pd.Series(mapping).to_csv("data/private_player_key.csv")

    # 6. Drop the original names for the public version
    return df.drop(columns=["player"])


def prepare_take_metadata(df):
    group_cols = ["session", "player_id", "violin", "excerpt"]
    df["take"] = df.groupby(group_cols).cumcount() + 1
    df["path"] = df.apply(
        lambda x: (
            f"Session {x.session}/{x.violin}/{x.player_id}/{x.excerpt}_{x['take']:02d}.wav"
        ),
        axis=1,
    )
    return df


def export_recordings(df, output_root):
    for row in tqdm.tqdm(df.itertuples(), total=len(df)):
        y, sr = librosa.load(
            row.raw_file, sr=None, offset=row.start, duration=row.duration
        )

        # Create the directory
        target_file = Path(output_root) / row.path
        target_file.parent.mkdir(parents=True, exist_ok=True)

        # Save the audio
        sf.write(target_file, y, sr)


if __name__ == "__main__":
    PROCESSED_FOLDER = Path("data/processed")

    metadata_df = get_excerpts_metadata_dataset()
    metadata_df = anonymize_players(metadata_df)
    metadata_df = prepare_take_metadata(metadata_df)

    metadata_df = metadata_df[
        metadata_df.violin.isin(["Klimke", "Levaggi", "Stoppani"])
    ].reset_index(drop=True)
    metadata_df = metadata_df[~metadata_df.excerpt.isin(["?", "free"])].reset_index(
        drop=True
    )
    print(f"Exporting {metadata_df.duration.sum() / 60 / 60} hours of audio")
    export_recordings(metadata_df, "data/processed")
    metadata_df.drop(["start", "end", "raw_file"], axis=1, inplace=True)
    metadata_df.to_csv(PROCESSED_FOLDER / "dataset.csv", index=False)
