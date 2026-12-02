import pinocchio as pin
import mujoco

if __name__ == "__main__":
    model= pin.buildModelFromMJCF("/home/scpv57/work/Doog_cfr/robot/DOOG-1.SLDASM/output.xml")
    data = model.createData()
    for i in range(1, model.njoints):
        joint = model.joints[i]
        q = data.q_in[joint.idx_q : joint.idx_q + joint.nq]
        print(model.names[i], q)

