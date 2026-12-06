2D FEM Solvers: API documentation
=================================

Documented functions from the Hertzian contact and diffusion finite element
solvers. Use the "On this page" sidebar to jump to a function.

Hertzian contact model: parallel element routines
-------------------------------------------------

.. automodule:: Hertzian_contact_model.fem_solver_hertzian
   :members:
   :show-inheritance:
   :private-members:

Hertzian contact model: post-processing
---------------------------------------

.. autofunction:: Hertzian_contact_model.fem.postprocess.element_strains

.. autofunction:: Hertzian_contact_model.fem.postprocess.element_stresses

.. autofunction:: Hertzian_contact_model.fem.postprocess.principal_stresses

.. autofunction:: Hertzian_contact_model.fem.postprocess.von_mises_stress

Diffusion Model Simulation: assembly, time stepping and walls
-------------------------------------------------------------

.. autofunction:: Diffusion_Model_Simulation.fem.assembly.assemble

.. autofunction:: Diffusion_Model_Simulation.fem.solver.backward_euler

.. autofunction:: Diffusion_Model_Simulation.fem.mesh.boundary_nodes
