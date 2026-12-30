within RocketModel.Vehicle;
package Propulsion "Ideal constant-thrust propulsion model from twostage_prop.dml"
  import Constants = RocketModel.Constants;
  import VehicleNESC = RocketModel.Generated.VehicleNESC;

  constant Real thrust_s1 = VehicleNESC.s1_thrust_n "Stage 1 thrust [N]";
  constant Real isp_s1 = VehicleNESC.s1_isp_s "Stage 1 specific impulse [s]";
  constant Real thrust_s2 = VehicleNESC.s2_thrust_n "Stage 2 thrust [N]";
  constant Real isp_s2 = VehicleNESC.s2_isp_s "Stage 2 specific impulse [s]";

  constant Real mdot_s1 = thrust_s1 / (isp_s1 * Constants.g0_prop) "Stage 1 propellant flow rate [kg/s]";
  constant Real mdot_s2 = thrust_s2 / (isp_s2 * Constants.g0_prop) "Stage 2 propellant flow rate [kg/s]";

  function thrustX "Total body-X thrust [N]"
    input Real s1_cmd;
    input Real s2_cmd;
    output Real T;
  algorithm
    T := thrust_s1 * s1_cmd + thrust_s2 * s2_cmd;
  end thrustX;

  function massFlowRate "Positive propellant consumption rate [kg/s]"
    input Real s1_cmd;
    input Real s2_cmd;
    output Real mdot;
  algorithm
    mdot := mdot_s1 * s1_cmd + mdot_s2 * s2_cmd;
  end massFlowRate;
end Propulsion;
