import logging

activation = {}
def get_activation(name):
    def hook(model, input, output):
        activation[name] = output.detach()
    return hook

def encoder_register_hooks(model, hook_loaction_list:list):
        for encoder_attr in hook_loaction_list:
            if hasattr(model.encoder, encoder_attr):
                layer = getattr(model.encoder, encoder_attr)
                layer.register_forward_hook(get_activation("encoder_"+encoder_attr))
            else:
                logging.warning(f"Encoder layer '{encoder_attr}' not found, skipping hook.")

def decoder_register_hooks(model, hook_loaction_list:list):
    if model.name == "unetplusplus-resnet34":
        for decoder_attr in hook_loaction_list:
            if hasattr(model.decoder.blocks, decoder_attr):
                layer = getattr(model.decoder.blocks, decoder_attr)
                layer.register_forward_hook(get_activation("decoder_blocks_"+decoder_attr))
            else:
                logging.warning(f"Decoder layer '{decoder_attr}' not found, skipping hook.")

    elif model.name == "deeplabv3-resnet34":
        for decoder_attr in hook_loaction_list:
            if hasattr(model.decoder, decoder_attr):
                layer = getattr(model.decoder, decoder_attr)
                layer.register_forward_hook(get_activation("decoder_"+decoder_attr))
            else:
                logging.warning(f"Decoder layer '{decoder_attr}' not found, skipping hook.")