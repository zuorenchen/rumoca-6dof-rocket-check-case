within RocketModel.Vehicle;
package Propulsion "Ideal constant-thrust propulsion model from twostage_prop.dml"
  import Constants = RocketModel.Constants;

  constant Real thrust_s1 = 17000000.0 "Stage 1 thrust [N]";
  constant Real isp_s1 = 360.0 "Stage 1 specific impulse [s]";
  constant Real thrust_s2 = 5000000.0 "Stage 2 thrust [N]";
  constant Real isp_s2 = 390.0 "Stage 2 specific impulse [s]";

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
