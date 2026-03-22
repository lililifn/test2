# Copyright (c) Zhao-Heng Yin
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

from lygra.robot.base import RobotInterface
import numpy as np 


class GGT(RobotInterface):
    def get_canonical_space(self):
        box_min = np.array([0.03, -0.02, 0.03], dtype=np.float32)
        box_max = np.array([0.06, 0.02, 0.10], dtype=np.float32)
        return box_min, box_max 
    
    def get_default_urdf_path(self):
        return './assets/hand/ggt_hand/ggt_hand.urdf'
    
    def get_contact_field_config(self):
        config = {
            "type": "v1",
            "movable_link": {},
            "static_link": {}
        }

        # for link in ["f1_y_link", "f4_y_link"]:
        #     config["movable_link"][link] = {
        #         "disabled_normal": [
        #             (np.array([0.0, 0.0, -1.0]), 0.5)
        #         ]
        #     }

        for link in ["f1_p3_link", "f2_p3_link", "f3_p3_link"]:
            config["movable_link"][link] = {
                "disabled_normal": [
                    (np.array([0.0, -1.0, 0.0]), 3.1415926/2),
                    
                    (np.array([-1.0, 0.0, 0.0]), 3.1415926*0.45),  #上下
                    (np.array([1.0, 0.0, 0.0]), 3.1415926*0.35), 

                    (np.array([0.0, 0.0, -1.0]), 3.1415926/8),
                    (np.array([0.0, 0.0, 1.0]), 3.1415926/8)

                ]
            }

        for link in ["f4_p3_link"]:
            config["movable_link"][link] = {
                "disabled_normal": [
                    (np.array([0.0, -1.0, 0.0]), 3.1415926/2),
                    
                    (np.array([-1.0, 0.0, 0.0]), 3.1415926*0.45),  #上下
                    (np.array([1.0, 0.0, 0.0]), 3.1415926*0.35),

                    # (np.array([0.0, 0.0, -1.0]), 3.1415926/8),
                    (np.array([0.0, 0.0, 1.0]), 3.1415926/8)

                ]
            }


        # for link in ["f1_y_link", "f4_y_link"]:
        #     config["movable_link"][link] = {
        #         "disabled_normal": [
        #             (np.array([0.0, 0.0, -1.0]), 3.1415926/2),
        #             (np.array([0.0, 0.0, 1.0]), 3.1415926/2),
        #             (np.array([0.0, 1.0, 0.0]), 3.1415926/2)
        #         ]
        #     }

        # for link in ["f1_p1_link", "f2_p1_link", "f3_p1_link", "f4_p1_link", "f1_p2_link", "f2_p2_link", "f3_p2_link", "f4_p2_link", "f5_r_link", "f5_p1_link", "f5_p2_link"]:
        #     config["movable_link"][link] = {
        #         "disabled_normal": [
        #             (np.array([0.0, 0.0, -1.0]), 3.1415926/2),
        #             (np.array([0.0, 0.0, 1.0]), 3.1415926/2),
        #             (np.array([0.0, 1.0, 0.0]), 3.1415926/4)
        #         ]
        #     }

        for link in ["f2_p2_link", "f3_p2_link"]:
            config["movable_link"][link] = {
                "disabled_normal": [
                    # (np.array([0.0, 0.0, -1.0]), 3.1415926/2),
                    # (np.array([0.0, 0.0, 1.0]), 3.1415926/2),
                    # (np.array([0.0, 1.0, 0.0]), 3.1415926/2)
                    (np.array([-1.0, 0.0, 0.0]), 3.1415926*0.45),  #上下
                    (np.array([1.0, 0.0, 0.0]), 3.1415926*0.45), 

                    (np.array([0.0, -1.0, 0.0]), 3.1415926/2),
                    (np.array([0.0, 0.0, 1.0]), 3.1415926/4),
                    (np.array([0.0, 0.0, -1.0]), 3.1415926/4)
                    
                ]
            }

        for link in ["f4_p2_link"]:
            config["movable_link"][link] = {
                "disabled_normal": [
                    # (np.array([0.0, 0.0, -1.0]), 3.1415926/2),
                    # (np.array([0.0, 0.0, 1.0]), 3.1415926/2),
                    # (np.array([0.0, 1.0, 0.0]), 3.1415926/2)
                    (np.array([-1.0, 0.0, 0.0]), 3.1415926*0.45),  #上下
                    (np.array([1.0, 0.0, 0.0]), 3.1415926*0.45), 

                    (np.array([0.0, -1.0, 0.0]), 3.1415926/2),
                    (np.array([0.0, 0.0, 1.0]), 3.1415926/4)
                    # (np.array([0.0, 0.0, -1.0]), 3.1415926/4)
                    
                ]
            }

        for link in ["f2_p1_link", "f3_p1_link", "f4_p1_link"]:
            config["movable_link"][link] = {
                "disabled_normal": [
                    (np.array([0.0, -1.0, 0.0]), 3.1415926/2), 

                    (np.array([-1.0, 0.0, 0.0]), 3.1415926*0.45),   #上下
                    (np.array([1.0, 0.0, 0.0]), 3.1415926*0.45),

                    # (np.array([0.0, 0.0, 1.0]), 3.1415926/2)
                    # (np.array([0.0, 0.0, -1.0]), 3.1415926/2),
                    # (np.array([0.0, 0.0, 1.0]), 3.1415926/2),
                    # (np.array([0.0, 1.0, 0.0]), 3.1415926/2)
                    (np.array([0.0, 0.0, -1.0]), 3.1415926/4),
                    (np.array([0.0, 0.0, 1.0]), 3.1415926/4)
                ]
            }

        for link in ["f1_p1_link"]:
            config["movable_link"][link] = {
                "disabled_normal": [
                    (np.array([0.0, -1.0, 0.0]), 3.1415926/2), 

                    (np.array([-1.0, 0.0, 0.0]), 3.1415926*0.45),   #上下
                    (np.array([1.0, 0.0, 0.0]), 3.1415926*0.45),

                    # (np.array([0.0, 0.0, 1.0]), 3.1415926/2)
                    # (np.array([0.0, 0.0, -1.0]), 3.1415926/2),
                    # (np.array([0.0, 0.0, 1.0]), 3.1415926/2),
                    # (np.array([0.0, 1.0, 0.0]), 3.1415926/2)
                    (np.array([0.0, 0.0, 1.0]), 3.1415926/4),
                    (np.array([0.0, 0.0, -1.0]), 3.1415926/4)
                ]
            }

        for link in ["f1_p2_link"]:
            config["movable_link"][link] = {
                "disabled_normal": [
                    (np.array([0.0, -1.0, 0.0]), 3.1415926/2), 

                    (np.array([-1.0, 0.0, 0.0]), 3.1415926*0.45),   #上下
                    (np.array([1.0, 0.0, 0.0]), 3.1415926*0.45),

                    # (np.array([0.0, 0.0, 1.0]), 3.1415926/2)
                    # (np.array([0.0, 0.0, -1.0]), 3.1415926/2),
                    # (np.array([0.0, 0.0, 1.0]), 3.1415926/2),
                    # (np.array([0.0, 1.0, 0.0]), 3.1415926/2)
                    (np.array([0.0, 0.0, 1.0]), 3.1415926/4),
                    (np.array([0.0, 0.0, -1.0]), 3.1415926/4)
                ]
            }


        for link in ["f5_p1_link"]:
            config["movable_link"][link] = {
                "disabled_normal": [
                    (np.array([0.0, -1.0, 0.0]), 3.1415926*0.9), 
                   
                    # (np.array([0.0, 0.0, 1.0]), 3.1415926/2)
                    # (np.array([0.0, 0.0, -1.0]), 3.1415926/2),
                    # (np.array([0.0, 0.0, 1.0]), 3.1415926/2),
                    # (np.array([0.0, 1.0, 0.0]), 3.1415926/2)
                    (np.array([0.0, 0.0, -1.0]), 3.1415926*0.35),
                    (np.array([0.0, 0.0, 1.0]), 3.1415926*0.35)
                ]
            }

        for link in ["f5_p2_link"]:
            config["movable_link"][link] = {
                "disabled_normal": [
                    (np.array([0.0, -1.0, 0.0]), 3.1415926*0.8), 
                    # (np.array([0.0, 1.0, 0.0]), 3.1415926*0.1), 
                    # (np.array([0.0, 0.0, 1.0]), 3.1415926/2)
                    # (np.array([0.0, 0.0, -1.0]), 3.1415926/2),
                    # (np.array([0.0, 0.0, 1.0]), 3.1415926/2),
                    # (np.array([0.0, 1.0, 0.0]), 3.1415926/2)
                    (np.array([0.0, 0.0, -1.0]), 3.1415926*0.35),
                    (np.array([0.0, 0.0, 1.0]), 3.1415926*0.35)
                ]
            }

        for link in ["f5_r_link"]:
            config["movable_link"][link] = {
                "disabled_normal": [
                    # (np.array([0.0, -1.0, 0.0]), 3.1415926/4), 
                    # (np.array([0.0, 1.0, 0.0]), 3.1415926/4), 
                    # (np.array([0.0, 0.0, 1.0]), 3.1415926/2)
                    # (np.array([0.0, 0.0, -1.0]), 3.1415926/2),
                    # (np.array([0.0, 0.0, 1.0]), 3.1415926/2),
                    # (np.array([0.0, 1.0, 0.0]), 3.1415926/2)
                    (np.array([-1.0, 0.0, 0.0]), 3.1415926/4),
                    (np.array([1.0, 0.0, 0.0]), 3.1415926/2),
                    (np.array([0.0, 0.0, -1.0]), 3.1415926/4),
                    (np.array([0.0, 0.0, 1.0]), 3.1415926/4)
                ]
            }

        # 2. 静态链路：补全allowed_normal字段（必填，空列表），保留base_link原名
        config["static_link"]["base_link"] = {
            "allowed_normal": [
                (np.array([[1.0, 0.0, 0.0]]), 3.1415926 * 0.25)
            ]
        }
        
        return config

    def get_active_joints(self):
        result = [ 
            "f1_y_joint",  "f1_p1_joint", "f1_p2_joint",  # 指1（4个）
            "f2_p1_joint", "f2_p2_joint",  # 指2（4个）
            "f3_p1_joint", "f3_p2_joint",  # 指3（4个）
            "f4_y_joint",  "f4_p1_joint", "f4_p2_joint",  # 指4（2个，不足16个）
            "f5_y_joint",  "f5_r_joint",  "f5_p2_joint"
        ]
        return result

    def get_mesh_scale(self):
        return 1.0

    def get_base_link(self):
        return "base_link"

    def get_static_links(self):
        return ["base_link"]
    
    

