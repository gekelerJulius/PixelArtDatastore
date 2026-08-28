from .cli import main

# guarded: the clean stage's pool starts workers with "spawn", and every spawned
# worker re-imports __main__. Unguarded, each one re-ran the whole CLI.
if __name__ == "__main__":
    main()
