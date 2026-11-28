"""生成或执行 Task B 新模板的只读清单导出；不推进求解、不保存模板。"""

import argparse
from pathlib import Path
import subprocess

from flow_control.cli.taskb_prepare import ROOT, _sha256, dump


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sim", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--starccm-path", required=True)
    parser.add_argument("--execution-mode", choices=("dry-run", "run"), default="dry-run")
    parser.add_argument("--force-reports", action="store_true", help="同时列出原生力报告的积分面、单位和方向")
    args = parser.parse_args(argv)
    out, sim = args.out.resolve(), args.sim.resolve()
    if out.exists() or not sim.is_file():
        parser.error("需要不存在的新目录及已有模板")
    out.mkdir(parents=True)
    source = (ROOT / "examples/ccm_gpu/ListSimPhysics.java").read_text()
    source = source.replace("public class ListSimPhysics", "public class InspectTaskBTemplate")
    source = source.replace("Simulation sim = getActiveSimulation();", '''Simulation sim = getActiveSimulation();
    sim.println("SIM_PHYSICAL_TIME " + sim.getSolution().getPhysicalTime());
    for (Object obj : sim.getRepresentationManager().getObjects()) {
      if (obj instanceof FvRepresentation) {
        FvRepresentation mesh = (FvRepresentation) obj;
        sim.println("SIM_MESH_CELLS " + mesh.getPresentationName() + " " + mesh.getCellCount());
      }
    }
    sim.println("SIM_INITIALIZED " + sim.getSolution().isInitialized());
    try {
      ImplicitUnsteadySolver unsteady = (ImplicitUnsteadySolver) sim.getSolverManager().getSolver(ImplicitUnsteadySolver.class);
      sim.println("SIM_TIME_STEP " + unsteady.getTimeStep().getValue());
    } catch (Exception error) { sim.println("SIM_TIME_STEP_ERROR " + error); }
    for (Object regionObj : sim.getRegionManager().getObjects()) {
      Region region = (Region) regionObj;
      sim.println("SIM_REGION " + region.getPresentationName());
      for (Object obj : region.getBoundaryManager().getObjects()) {
        Boundary boundary = (Boundary) obj;
        sim.println("SIM_BOUNDARY " + region.getPresentationName() + "/" + boundary.getPresentationName()
          + " TYPE " + boundary.getBoundaryType().getPresentationName());
        if (boundary.getBoundaryType().getPresentationName().equals("Velocity Inlet")) {
          try {
            star.flow.VelocityMagnitudeProfile velocity = boundary.getValues().get(star.flow.VelocityMagnitudeProfile.class);
            ProfileMethod method = velocity.getMethod();
            sim.println("SIM_INLET_VELOCITY_METHOD " + boundary.getPresentationName() + " " + method.getClass().getSimpleName());
            if (method instanceof ConstantScalarProfileMethod) {
              ScalarPhysicalQuantity quantity = ((ConstantScalarProfileMethod) method).getQuantity();
              sim.println("SIM_INLET_VELOCITY " + boundary.getPresentationName() + " " + quantity.getValue()
                + " UNIT " + quantity.getUnits().getPresentationName());
            }
          } catch (Exception error) { sim.println("SIM_INLET_VELOCITY_ERROR " + error); }
        }
      }
    }
    for (Object obj : sim.getReportManager().getObjects()) {
      star.base.report.Report report = (star.base.report.Report) obj;
      sim.println("SIM_REPORT " + report.getClass().getSimpleName() + " " + report.getPresentationName());
    }''')
    if args.force_reports:
        marker = 'sim.println("SIM_REPORT " + report.getClass().getSimpleName() + " " + report.getPresentationName());'
        source = source.replace(marker, marker + """
      if (report instanceof star.flow.ForceReport) {
        star.flow.ForceReport force = (star.flow.ForceReport) report;
        sim.println("SIM_FORCE|" + force.getPresentationName() + "|" + force.getUnits().getPresentationName()
          + "|" + force.getCoordinateSystem().getPresentationName() + "|" + force.getDirection().getRawVector()
          + "|" + (force.getForceOption().getSelected() == star.flow.ForceReportForceOption.PRESSURE_AND_SHEAR ? "PRESSURE_AND_SHEAR" : "OTHER") + "|" + force.getReferencePressure().getSIValue());
        for (Object selected : force.getParts().getObjects()) {
          sim.println("SIM_FORCE_PART|" + force.getPresentationName() + "|" + selected.getClass().getSimpleName()
            + "|" + selected.toString());
        }
      }""")
    macro = out / "InspectTaskBTemplate.java"
    macro.write_text(source)
    command = [args.starccm_path, "-np", "1", "-batch", str(macro), str(sim)]
    record = dict(sim=str(sim), sha256=_sha256(sim), command=command, execution_mode=args.execution_mode,
                  advances_solver=False, saves_sim=False, compatibility_review="待用户本人核验")
    dump(out / "taskB_inspection_plan.json", record)
    if args.execution_mode == "run":
        with (out / "run_console.log").open("x") as log:
            result = subprocess.run(command, cwd=out, stdout=log, stderr=subprocess.STDOUT)
        print(f"只读清单导出返回码 {result.returncode}；日志：{out / 'run_console.log'}")
        return result.returncode
    print(f"只读宏已生成，未启动 STAR：{macro}")
    return 0
