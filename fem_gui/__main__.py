from .app import main

# Guard needed: worker processes started with "spawn" (macOS, Windows)
# re-import the main module, and must not open another window.
if __name__ == "__main__":
    main()
