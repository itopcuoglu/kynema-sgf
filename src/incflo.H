#ifndef INCFLO_H
#define INCFLO_H

#include <AMReX_AmrCore.H>
#include <AMReX_MultiFabUtil.H>
#include <AMReX_ParmParse.H>
#include <AMReX_iMultiFab.H>
#include <hydro_NodalProjector.H>

#include "src/incflo_enums.H"
#include "src/CFDSim.H"
#include "src/core/SimTime.H"
#include "src/core/FieldRepo.H"
#include "src/overset/OversetOps.H"

#include "src/boundary_conditions/field_boundary_fill/ReadERFFunction.H"
class MultiBlockContainer;
namespace kynema_sgf {
namespace pde {
class PDEBase;
}
class RefinementCriteria;
class RefineCriteriaManager;
} // namespace kynema_sgf

/*
 *  Kynema-SGF driver code
 *
 *  Code that implements initialization and time-stepping logic.
 *
 *  This module documents the high-level driver code that is manages the
 *  initialization and execution of the time-integration algorithm when invoked
 *  from the executable. Currently there are two phases during Kynema-SGF
 * execution:
 *
 *
 *
 *  - **Initialization** incflo::ReadParameters "Read input parameters",
 *  incflo::InitData "initialize mesh, physics modules, etc.".
 *
 *  - **Time loop** Run user-defined number of timesteps incflo::Evolve
 *  "in a loop" that incflo::advance "advances" the flow-field.
 *
 *
 */

/* Kynema-SGF driver class */
class incflo : public amrex::AmrCore
{
public:
    incflo();
    ~incflo() override;

    // Initialize multilevel AMR data
    void InitData();

    // Evolve solution to final time through repeated calls to Advance()
    void Evolve();

    // Tag cells for refinement
    void
    ErrorEst(int lev, amrex::TagBoxArray& tags, amrex::Real time, int ngrow)
        override;

    // Make a new level from scratch using provided BoxArray and
    // DistributionMapping Only used during initialization
    void MakeNewLevelFromScratch(
        int lev,
        amrex::Real time,
        const amrex::BoxArray& new_grids,
        const amrex::DistributionMapping& new_dmap) override;

    // Make a new level using provided BoxArray and DistributionMapping,
    // and fill with interpolated coarse level data
    void MakeNewLevelFromCoarse(
        int lev,
        amrex::Real time,
        const amrex::BoxArray& ba,
        const amrex::DistributionMapping& dm) override;

    // Remake an existing level using provided BoxArray and DistributionMapping,
    // and fill with existing fine and coarse data
    void RemakeLevel(
        int lev,
        amrex::Real time,
        const amrex::BoxArray& ba,
        const amrex::DistributionMapping& dm) override;

    // Delete level data
    void ClearLevel(int lev) override;

    void init_mesh();
    void init_kynema_sgf_modules();
    void prepare_for_time_integration();
    bool regrid_and_update();
    void pre_advance_stage1();
    void pre_advance_stage2();
    void prepare_time_step();
    void do_advance(int fixed_point_iteration);
    void advance(int fixed_point_iteration);
    void prescribe_advance();
    void post_advance_work();

    kynema_sgf::CFDSim& sim() { return m_sim; }
    const kynema_sgf::SimTime& time() const { return m_time; }
    kynema_sgf::FieldRepo& repo() { return m_repo; }
    const kynema_sgf::FieldRepo& repo() const { return m_repo; }

    kynema_sgf::pde::PDEBase& icns() { return m_sim.pde_manager().icns(); }
    const kynema_sgf::pde::PDEBase& icns() const
    {
        return m_sim.pde_manager().icns();
    }
    kynema_sgf::pde::PDEMgr::TypeVector& scalar_eqns()
    {
        return m_sim.pde_manager().scalar_eqns();
    }
    const kynema_sgf::pde::PDEMgr::TypeVector& scalar_eqns() const
    {
        return m_sim.pde_manager().scalar_eqns();
    }

    kynema_sgf::Field& velocity() const { return m_repo.get_field("velocity"); }
    kynema_sgf::Field& density() const { return m_repo.get_field("density"); }
    kynema_sgf::Field& temperature() const
    {
        return m_repo.get_field("temperature");
    }
    kynema_sgf::Field& pressure() const { return m_repo.get_field("p"); }
    kynema_sgf::Field& grad_p() const { return m_repo.get_field("gp"); }

    void compute_dt();
    void compute_prescribe_dt();
    void advance_time() { m_time.advance_time(); }

    void ApplyPredictor(
        bool incremental_projection = false, int fixed_point_iteration = 0);
    void ApplyCorrector();
    void ApplyPrescribeStep();

    void ApplyProjection(
        amrex::Vector<amrex::MultiFab const*> density,
        amrex::Real time,
        amrex::Real scaling_factor,
        bool incremental);

    // Initialize Physics instances as well as PDEs (include turbulence models)
    void init_physics_and_pde();

    void ReadCheckpointFile();

    void SetMultiBlockPointer(MultiBlockContainer* mbc) { m_sim.set_mbc(mbc); }
    void set_read_erf(ReadERFFunction fcn)
    {
        m_sim.set_read_erf(std::move(fcn));
    }

private:
    //
    // member variables
    //

    kynema_sgf::CFDSim m_sim;
    kynema_sgf::SimTime& m_time;
    kynema_sgf::FieldRepo& m_repo;
    kynema_sgf::OversetOps m_ovst_ops;

    std::unique_ptr<kynema_sgf::RefineCriteriaManager> m_mesh_refiner;

    // Be verbose?
    int m_verbose = 0;

    // Initial projection / iterations
    bool m_do_initial_proj = true;
    int m_initial_iterations = 3;

    bool m_use_godunov = true;

    // Prescribe advection velocity
    bool m_prescribe_vel = false;

    // Perform a dry run (0 steps, output plotfile)
    bool m_dry_run = false;

    // Fixed point iterations every timestep
    int m_fixed_point_iterations{1};

    //! Project in delta form in the predictor: solve for the pressure
    //! increment and add it to the old pressure, instead of solving for the
    //! new pressure directly (input incflo.incremental_projection)
    bool m_incremental_projection{false};

    //! Overset: keep the received velocity at fringe cells (iblank_cell ==
    //! -1) instead of resetting it to the old state in the predictor.
    //! 0: off (default), 1: restore after the predictor RHS, before the
    //! diffusion solve, 2: also restore after the nodal projection
    int m_keep_fringe_velocity{0};

    //! Overset: subtract the domain mean of the nodal pressure after each
    //! nodal projection. With overset, SGF takes its pressure level from the
    //! fringe values the other solver sends, which takes its own from SGF; on a
    //! fully periodic domain nothing anchors that level and it drifts.
    bool m_pin_pressure_mean{false};

    //! Overset, with m_keep_fringe_velocity > 0: on the first outer pass of
    //! a step, use 2 u^n - u^{n-1} at fringe cells for the new state (the
    //! diffusion solve and the projection) instead of the received u^n, with
    //! u^{n-1} the value received on the previous step's first pass. The old
    //! state keeps the received u^n.
    //! 0: off (default); 1: as above; 2: extrapolate from the values received
    //! on the last pass of the previous two steps instead (see
    //! m_fringe_vel_hist). With a moving mesh the first pass receives u^n
    //! from donor nodes that have already moved, i.e. shifted by one step of
    //! motion, while the last pass of a step receives values solved at the
    //! donors' current positions; SGF's fringe cells do not move.
    int m_extrapolate_fringe_velocity{0};

    //! Always project (U* - U^n + dt Gp) instead of (U* + dt Gp), the form
    //! otherwise used only when dt drops below 0.1 dt^{n-1}: the divergence
    //! left in U^n by the approximate projection is then not projected
    //! again, so it does not enter the pressure as div(U^n)/dt.
    bool m_project_velocity_increment{false};
    //! Velocity received at fringe cells on the previous step's first pass
    //! (components 0..2) and a flag (last component, 1 once it holds data).
    //! Checkpointed, so that a restarted run extrapolates its first step as
    //! a continuous run would.
    kynema_sgf::Field* m_fringe_vel_prev{nullptr};
    //! For m_extrapolate_fringe_velocity = 2: three blocks of the velocity
    //! received at fringe cells and a flag (1 once it holds data), each
    //! AMREX_SPACEDIM + 1 components: block 0 the latest pass of the current
    //! step, block 1 the last pass of the previous step, block 2 the last
    //! pass of the step before. Checkpointed.
    kynema_sgf::Field* m_fringe_vel_hist{nullptr};

    // number of cells on all levels including covered cells
    amrex::Long m_cell_count{-1};

    DiffusionType m_diff_type = DiffusionType::Crank_Nicolson;

    // reconstruct true pressure
    bool m_reconstruct_true_pressure{false};

    //
    // end of member variables
    //

    amrex::FabFactory<amrex::FArrayBox> const& Factory(int lev) const
    {
        return m_repo.factory(lev);
    }

    bool need_divtau() const
    {
        return (m_use_godunov || (DiffusionType::Implicit != m_diff_type));
    }
    ///////////////////////////////////////////////////////////////////////////
    //
    // setup
    //
    ///////////////////////////////////////////////////////////////////////////

    void CheckAndSetUpDryRun();
    void ReadParameters();
    void InitialProjection();
    void InitialIterations();

    ///////////////////////////////////////////////////////////////////////////
    //
    // utilities
    //
    ///////////////////////////////////////////////////////////////////////////
    void PrintMaxValues(const std::string& header);
    void PrintMaxVelLocations(const std::string& header);
    void PrintMaxVel(int lev) const;
    void PrintMaxGp(int lev) const;
    void CheckForNans(int lev) const;
};

#endif
