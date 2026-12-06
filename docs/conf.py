project = "2D FEM Solvers"
html_title = "2D FEM Solvers"
extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinx.ext.mathjax",
    "sphinx_copybutton",
]
html_theme = "furo"
html_show_copyright = False

# Show assemble(...) instead of Diffusion_Model_Simulation.fem.assembly.assemble(...)
add_module_names = False
toc_object_entries_show_parents = "hide"

# Put each return type next to its description instead of on a separate line
napoleon_use_rtype = False

# The copy button skips the >>> and ... prompts in examples
copybutton_prompt_text = r">>> |\.\.\. "
copybutton_prompt_is_regexp = True
