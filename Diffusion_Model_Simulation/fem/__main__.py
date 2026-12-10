from .cli import main

# Guard needed: worker processes started with "spawn" (macOS, Windows)
# re-import the main module, and must not run the solver again.
if __name__ == "__main__":
    main()
