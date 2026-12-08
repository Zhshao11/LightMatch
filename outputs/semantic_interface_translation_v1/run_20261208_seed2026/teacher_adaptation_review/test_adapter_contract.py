"""Synthetic interface tests only: no real file, teacher or parameter update."""
import json
import struct
import sys
import tempfile
from pathlib import Path
import unittest
import zlib

import numpy as np
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[3]
sys.path[:0]=[str(HERE),str(ROOT/'src')]
from adapter_contract import gray_to_rgb_shape_only,postprocess_native,snapshot_named_state,assert_state_unchanged
from read_png_headers import inspect_header
from lightmatch.experiments.semantic_translation import extract_interfaces,restore_labels,resize_crop_matrix


class ContractTests(unittest.TestCase):
    def test_01_unresolved_real_class_mapping_rejects_before_use(self):
        mapping=json.loads((HERE/'class_mapping.json').read_text())
        self.assertFalse(mapping['sar']['channel_semantics_verified'])
        with self.assertRaises(PermissionError):
            postprocess_native(np.ones((2,2,5))/5,kind='probabilities',class_by_channel=[None]*5,
                class_contract_verified=False,image_valid=np.ones((2,2),bool),geometry_valid=np.ones((2,2),bool))

    def test_02_unknown_winner_is_invalid_not_reassigned(self):
        # This order is an invented fixture, not the actual SAR class order.
        probabilities=np.array([[[.6,.4,0],[.1,.7,.2]],[[.1,.2,.7],[.8,.1,.1]]])
        result=postprocess_native(probabilities,kind='probabilities',class_by_channel=[-1,10,20],
            class_contract_verified=True,image_valid=np.ones((2,2),bool),geometry_valid=np.ones((2,2),bool))
        np.testing.assert_array_equal(result['labels'],[[-1,10],[20,-1]])
        np.testing.assert_array_equal(result['native_class_id'],[[0,1],[2,0]])
        self.assertEqual(result['confidence_raw_max'][0,0],.6)

    def test_03_masks_and_complete_channel_mapping(self):
        probabilities=np.array([[[.2,.8],[.9,.1]]]);valid=np.array([[True,False]])
        r=postprocess_native(probabilities,kind='probabilities',class_by_channel=[1,2],class_contract_verified=True,
            image_valid=valid,geometry_valid=np.ones((1,2),bool))
        np.testing.assert_array_equal(r['labels'],[[2,-1]])
        for incomplete in ([1],[1,None]):
            with self.assertRaises(ValueError):postprocess_native(probabilities,kind='probabilities',class_by_channel=incomplete,
                class_contract_verified=True,image_valid=valid,geometry_valid=valid)

    def test_04_nonfinite_and_invalid_probabilities_stop(self):
        for scores in (np.full((1,1,3),np.nan),np.ones((1,1,3)),np.array([[[-1.,1.,1.]]])):
            with self.assertRaises(ValueError):postprocess_native(scores,kind='probabilities',class_by_channel=[0,1,-1],
                class_contract_verified=True,image_valid=np.ones((1,1),bool),geometry_valid=np.ones((1,1),bool))

    def test_05_gray_replication_is_only_shape_and_has_exact_equal_channels(self):
        gray=np.array([[0,127],[255,3]],np.uint8);rgb=gray_to_rgb_shape_only(gray)
        self.assertEqual(rgb.shape,(2,2,3));self.assertEqual(rgb.dtype,np.uint8)
        for c in range(3):np.testing.assert_array_equal(rgb[...,c],gray)

    def test_06_full_named_state_detects_BN_parameter_and_added_buffer_changes(self):
        state={'weight':np.ones((2,2),np.float32),'BN.moving_mean':np.zeros(2,np.float32),
               'BN.moving_variance':np.ones(2,np.float32),'BN.num_batches_tracked':np.array(4,np.int64)}
        before=snapshot_named_state(state);assert_state_unchanged(before,state)
        for key in state:
            other={k:v.copy() for k,v in state.items()};other[key]=other[key]+1
            with self.assertRaises(RuntimeError):assert_state_unchanged(before,other)
        with self.assertRaises(RuntimeError):assert_state_unchanged(before,{**state,'new':np.zeros(1)})

    def test_07_invalid_semantics_do_not_create_ground_interfaces(self):
        self.assertEqual(extract_interfaces(np.array([[1,-1],[1,-1]])),{})
        self.assertEqual(set(extract_interfaces(np.array([[1,2],[1,2]]))),{(1,2)})

    def test_08_label_coordinate_restore_preserves_IDs_and_ignore(self):
        labels=np.array([[1,-1],[2,3]])
        restored=restore_labels(labels,resize_crop_matrix((4,4),(2,2)),(4,4))
        np.testing.assert_array_equal(restored,np.repeat(np.repeat(labels,2,0),2,1))

    def test_09_header_reader_stops_before_synthetic_pixel_payload(self):
        for color in (0,2,3,6):
            data=struct.pack('>IIBBBBB',256,256,8,color,0,0,0)
            header=b'\x89PNG\r\n\x1a\n'+struct.pack('>I',13)+b'IHDR'+data+struct.pack('>I',zlib.crc32(b'IHDR'+data)&0xffffffff)
            with tempfile.TemporaryDirectory() as tmp:
                p=Path(tmp)/'SYNTHETIC_HEADER.png';p.write_bytes(header+b'IDAT_PAYLOAD_MUST_NOT_BE_READ')
                result=inspect_header(p)
                self.assertEqual(result['bytes_read'],33);self.assertEqual(result['color_type'],color)
                self.assertFalse(result['IDAT_read']);self.assertEqual(result['pixels_decoded'],0)

    def test_10_logit_postprocessing_is_finite_without_changing_full_argmax(self):
        logits=np.array([[[10000.,9999.,-10000.]]])
        result=postprocess_native(logits,kind='logits',class_by_channel=[-1,10,20],class_contract_verified=True,
            image_valid=np.ones((1,1),bool),geometry_valid=np.ones((1,1),bool))
        self.assertEqual(result['native_class_id'][0,0],0);self.assertEqual(result['labels'][0,0],-1)
        self.assertTrue(np.isfinite(result['confidence_raw_max']).all())

    def test_11_corrupt_IHDR_rejected_and_state_shape_dtype_changes_rejected(self):
        payload=struct.pack('>IIBBBBB',256,256,8,0,0,0,0)
        header=b'\x89PNG\r\n\x1a\n'+struct.pack('>I',13)+b'IHDR'+payload+struct.pack('>I',0)
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'BAD_SYNTHETIC_HEADER.png';p.write_bytes(header)
            with self.assertRaises(ValueError):inspect_header(p)
        original={'scalar':np.array(1,np.float32)};snapshot=snapshot_named_state(original)
        for new in (np.array([1],np.float32),np.array(1,np.float64)):
            with self.assertRaises(RuntimeError):assert_state_unchanged(snapshot,{'scalar':new})


if __name__=='__main__':unittest.main(verbosity=2)
