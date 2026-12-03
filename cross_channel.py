
import math
import torch
# This stores parameters to be learned automatically
import torch.nn as nn
# This is used for functions that do not have learned parameters
import torch.nn.functional as F
from transformer_pipeline.model import ModelConfig, PositionalEncoding, SignEncoder

# Define the Multi-channel encoder via a class
# The input to this would be a batch of videos, each with T frames, each frame has three channels of 256 dimensions

def make_ff(d, d_ff):
    """
    Creates a neural network 
    First Layer: takes a input of d to d_ff hidden units
    Second: RELU activation function
    Final layer: takes a hidden unit to ouput of dim d
    """
    return nn.Sequential(nn.Linear(d, d_ff), nn.ReLU(), nn.Linear(d_ff, d))

def attend(query, Ks, Vs, mask):

    d = query.size(-1)
    # compute the dot product of query with all the ks
    dot_product = query @ Ks.transpose(1,2) / math.sqrt(d)
    if mask.dim() == 2:
        mask = mask.unsqueeze(1)
    dot_product = dot_product.masked_fill(mask,float('-inf'))

    # apply the softmax()
    dot_product = F.softmax(dot_product, dim=-1)

    # apply to the key values
    return dot_product @ Vs

class MultiChannelAttention(nn.Module):
    # we inherit from the nn.Module so that we inherit its attributes required for Pytorch training
    # essentially it becomes a Pytorch class
    def __init__(self, num_channels, embedding_size, hidden_units):
        super().__init__()
        self.num_channels = num_channels
        def mk(f):
            # creates a list of modules given a function 
            # we need it to ensure that we apply the same function for the three articulators
            # f is a module like linear matrix, layer norm, RELU etc.
            return nn.ModuleList([f() for i in range(num_channels)])
        # now we initialize the attributes that "hold" the different parts of the multi-channel architecture
        # Note, that we are pass a function that returns our desired function because 
        # mk() calls each f() with no input so we're calling the wrapper function that returns the input
        # First: normalization layers 
        # Norm applied before attention block
        self.norm1 = mk(lambda: nn.LayerNorm(embedding_size))
        # Norm applied before the FFN
        self.norm2 = mk(lambda: nn.LayerNorm(embedding_size))
        # QKV matrices
        self.q = mk(lambda: nn.Linear(embedding_size,embedding_size))
        self.k = mk(lambda: nn.Linear(embedding_size,embedding_size))
        self.v = mk(lambda: nn.Linear(embedding_size,embedding_size))
        # FFN

        self.ffn = mk(lambda: make_ff(embedding_size, hidden_units))

    def forward(self, input, pad_masks):
        """
        This actually computes the result for each channel in one input
        input = [hand_embeddings_across_frames, mouth_embeddings_across_frames, pose_embeddings_across_frames]
        input has passed through the channel specific section
        The pad masks, these are computed somewhere else, and they essentially go through all the videos and checks the maximum length, then loops
        through all the vidoes and checks if it < max len. Anything that is < will be padded i.e the padmasks is set to true for the frames that are padded
        In the same way as input it is input_masks = [hand_mask, mouth_mask, pose_mask]

        Why is this important: because padded "embeddings" should not contribute to the attention block
        """
        l = []
        # We do the normalization first because in Fig 2 they apply layer norm before doing the QKV calculation
        # We have seperate for l ("Q"), K and V
        for i in range(self.num_channels):
            # per channel we will do the normalization and note down the results
            norm_func = self.norm1[i]
            l.append(norm_func(input[i]))
        K = []
        for i in range(self.num_channels):
            # per channel we will multiiply with K and note down the results
            k_res = self.k[i]
            K.append(k_res(l[i]))
        V = []
        for i in range(self.num_channels):
            # per channel we will multiiply with V and note down the results
            v_res = self.v[i]
            V.append(v_res(l[i]))
        # So for each channel we have established the keys and values for each channel
        # These will be continually referenced during the attention blocks
        
        full = []
        for i in range(self.num_channels):
            # set the query which is the current channel -> make sure you use the normalized version 
            q_res = self.q[i](l[i])

            # collect the keys and values we will attend to 
            possible_K = []
            possible_V = []
            mask = []
            for j in range(self.num_channels):
                if i != j:
                    possible_K.append(K[j])
                    possible_V.append(V[j])
                    mask.append(pad_masks[j])
            # stack vertically, i.e along the time axis
            possible_K = torch.cat(possible_K, dim=1)
            possible_V = torch.cat(possible_V, dim=1)
            mask = torch.cat(mask, dim=1)
            # TODO: fix this function
            weighted_vector = attend(q_res, possible_K, possible_V, mask)
            # the weighted vector for this channel is added to the norm value, because of residual connections
            # we dont replace the vector but add to it so that its not learning a new vector all over again
            
            x = input[i]  + weighted_vector
            norm2_func = self.norm2[i]
            ffn_func = self.ffn[i]
            x = x + ffn_func(norm2_func(x))
            full.append(x) 
        return full
 
# Positional encoding that adds frame-order information to embeddings.
# Transformer encoder that combines information across video frames.
# Text decoder that uses encoded video and previous tokens to predict the next token.
# Training step with teacher forcing, padding-aware loss, backpropagation, and weight updates.
# Checkpointing to save and restore the model and optimizer.
# Synthetic demo and tests verifying shapes, gradients, masking, loss reduction, and checkpoint restoration.

class MultiChannelDecoderSelfAttention(nn.Module):
       def __init__(self, embedding_size):
        super().__init__()
        self.norm1 = nn.LayerNorm(embedding_size)
        self.q = nn.Linear(embedding_size,embedding_size)
        self.k = nn.Linear(embedding_size,embedding_size)
        self.v = nn.Linear(embedding_size,embedding_size)

       def forward(self, translated_sentence, pad_masks):
        x = self.norm1(translated_sentence)
        # we need to create a mask so that each word can only look at itself and previous words
        # this gives us the number of words in the sentence 
        n = translated_sentence.size(1)
        # create n x n mask
        # TODO: why  device=x.device
        mask = torch.ones(n,n, dtype=torch.bool, device=x.device)
        mask = torch.triu(mask, diagonal=1)
        mask = mask[None,:,:] | pad_masks[:,None,:]
        query = self.q(x)
        K = self.k(x)
        V = self.v(x)
        a_res = attend(query,K,V,mask)
        return translated_sentence + a_res

            
class MultiChannelDecoderCrossAttention(nn.Module):
       def __init__(self, num_channels, embedding_size, hidden_units):
        super().__init__()
        self.num_channels = num_channels
        self.norm1 = nn.LayerNorm(embedding_size)
        self.norm2 = nn.LayerNorm(embedding_size)
        self.q = nn.Linear(embedding_size,embedding_size)
        self.k = nn.ModuleList([nn.Linear(embedding_size, embedding_size) for _ in range(num_channels)])
        self.v = nn.ModuleList([nn.Linear(embedding_size, embedding_size) for _ in range(num_channels)])
        self.ffn = make_ff(embedding_size, hidden_units)

       def forward(self, self_attention_output, encoder_output, pad_masks):
        norm1_func = self.norm1
        query_func = self.q
        query = query_func(norm1_func(self_attention_output))
        res = []
        for i in range(len(encoder_output)):
            k_func = self.k[i]
            v_func = self.v[i]
            K = k_func(encoder_output[i])
            V = v_func(encoder_output[i])
            a_res = attend(query,K, V, pad_masks[i])
            res.append(a_res)
        total = torch.stack(res).mean(dim=0)
        norm2_func = self.norm2
        ffn_func = self.ffn 
        x = self_attention_output + total
        x = x + ffn_func(norm2_func(x))
        return x

class MultiChannelDecoderLayer(nn.Module):
    def __init__(self, num_channels, embedding_size, hidden_units):
        super().__init__()
        self.self_attn = MultiChannelDecoderSelfAttention(embedding_size)
        self.cross_attn = MultiChannelDecoderCrossAttention(num_channels,embedding_size, hidden_units)

    def forward(self, translated_sentence, pre_translation_pad_mask,encoder_outputs, post_translation_pad_mask):
        one = self.self_attn.forward(translated_sentence, post_translation_pad_mask)
        two = self.cross_attn.forward(one, encoder_outputs, pre_translation_pad_mask)
        return two 


class MultiChannelDecoder(nn.Module):
     def __init__(self, num_layers, num_channels, embedding_size, hidden_units, vocab_size,pad_id=0, max_len=128):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_size)
        self.position = PositionalEncoding(embedding_size, max_len)
        self.scale = math.sqrt(embedding_size)
        self.layers = nn.ModuleList([MultiChannelDecoderLayer(num_channels,embedding_size, hidden_units) for _ in range(num_layers)])
        self.final_norm = nn.LayerNorm(embedding_size)
        self.ffn = nn.Linear(embedding_size, vocab_size)
        self.pad_id = pad_id

     def forward(self, tokens_translated, pre_translation_pad_mask, encoder_output):
         # done: embedding + positional encoding
         text_pad_mask = tokens_translated.eq(self.pad_id)
         x = self.position(self.embedding(tokens_translated) * self.scale)
         for layer in self.layers:
            x = layer.forward(x,pre_translation_pad_mask,encoder_output,text_pad_mask)
         norm_func = self.final_norm
         return self.ffn(norm_func(x))



class MultiChannelEncoder(nn.Module):
     def __init__(self, num_layers, num_channels, embedding_size, hidden_units):
        super().__init__()
        self.layers = nn.ModuleList([MultiChannelAttention(num_channels, embedding_size,hidden_units) for _ in range(num_layers)])
        
     def forward(self, channel_inputs, pad_mask):
         x = channel_inputs
         for layer in self.layers:
            x = layer.forward(x, pad_mask)
         return x

class MultiChannelFullLayer(nn.Module):
     def __init__(self, enc_num_layers, enc_hidden_units, dec_num_layers,dec_hidden_units, embedding_size, translated_sentence, vocab_size, num_channels=3):
        super().__init__()
        self.encoder = MultiChannelEncoder(enc_num_layers,num_channels,embedding_size, enc_hidden_units)
        self.decoder = MultiChannelDecoder(dec_num_layers,num_channels,embedding_size,dec_hidden_units,vocab_size)

     def forward(self, embedded_videos, in_pad_masks, out_pad_masks,translated_sentence ):
        encoder_output = self.encoder(embedded_videos, in_pad_masks)
        return self.decoder(translated_sentence, in_pad_masks, encoder_output)
     
    
